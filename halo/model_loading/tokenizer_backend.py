"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default), or ``gigatoken`` (optional extra), a proxy
encoding through gigatoken's Rust encoder after verifying on a probe set that both produce identical ids. Also the
``HALO_TOKENIZER_BACKEND`` override, a fast tokenizer's serialization without per-call truncation and padding, and the
encoder a loader offers for building ahead of the resolve."""

from __future__ import annotations

import contextlib
import logging
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np

from halo.env import env_str

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from transformers import PreTrainedTokenizer

try:
    import gigatoken
except ImportError:
    gigatoken = None

logger = logging.getLogger(__name__)

TokenizerBackend = Literal["hf", "gigatoken"]
TOKENIZER_BACKENDS: tuple[str, ...] = get_args(TokenizerBackend)

_PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)
# Cap the special-token join probe (a tokenizer can declare hundreds of specials).
_MAX_SPECIAL_TOKEN_PROBES = 8
# Shorter than every probe, so the comparison truncates; production paths encode with truncation=True.
_TRUNCATION_PROBE_LENGTH = 4
# The per-text call is probed with and without special tokens, untruncated and truncated.
_CALL_PROBES = tuple(
    {"add_special_tokens": add_special_tokens, **truncation}
    for add_special_tokens in (False, True)
    for truncation in ({}, {"truncation": True, "max_length": _TRUNCATION_PROBE_LENGTH})
)


# The proxy's own attributes; every other name reads and writes the wrapped tokenizer.
_PROXY_ATTRIBUTES = ("_wrapped", "_encoder", "_compat", "_serialization", "_added_tokens")

# The latest offer alone: a loader's next one replaces it, so an offer nobody takes holds one tokenizer at most.
_encoder_offers: deque[_EncoderOffer] = deque(maxlen=1)


@dataclass
class _EncoderOffer:
    """A proxy whose encoder may be built before its tokenizer is resolved, and whether that build is still owed."""

    proxy: GigatokenTokenizerProxy
    per_text: bool
    pending: bool = True


def _equivalence_probes(tokenizer: PreTrainedTokenizer, rendered: bool) -> list[str]:
    """The probe texts; ``rendered`` adds a conversation through the chat template, which only an encoder of rendered
    conversations is owed: compiling a large template costs more than every other probe together."""
    probes = list(_PROBE_TEXTS)
    special_tokens = [tok for tok in tokenizer.all_special_tokens if isinstance(tok, str)]
    if special_tokens:
        probes.append(" text between ".join(special_tokens[:_MAX_SPECIAL_TOKEN_PROBES]))
    if rendered and getattr(tokenizer, "chat_template", None):
        try:
            probes.append(
                tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": "backend probe?"},
                        {"role": "assistant", "content": "backend probe."},
                    ],
                    tokenize=False,
                )
            )
        except Exception as exc:  # a template needing extra kwargs is not a backend defect
            logger.debug("Skipping chat-template equivalence probe (render failed: %s)", exc)
    return probes


@contextlib.contextmanager
def _truncation_and_padding_kept(tokenizer: PreTrainedTokenizer) -> Iterator[None]:
    """The HF tokenizer's truncation and padding as the block found them: a call leaves its own on the Rust tokenizer,
    and the caller's tokenizer must come back encoding as it did."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        yield
        return
    truncation, padding = backend.truncation, backend.padding
    try:
        yield
    finally:
        if truncation is None:
            backend.no_truncation()
        else:
            backend.enable_truncation(**truncation)
        if padding is None:
            backend.no_padding()
        else:
            backend.enable_padding(**padding)


def serialized_tokenizer(tokenizer: PreTrainedTokenizer) -> str:
    """The fast tokenizer's serialized state with its truncation and padding cleared: a call with ``truncation=`` or
    ``padding=`` leaves its own there, and the rest serializes in a fixed order in every process. A gigatoken proxy
    gives the one it took once."""
    if type(tokenizer) is GigatokenTokenizerProxy:
        return tokenizer.serialized
    backend = tokenizer.backend_tokenizer
    with _truncation_and_padding_kept(tokenizer):
        backend.no_truncation()
        backend.no_padding()
        return backend.to_str()


def _verify_equivalence(
    tokenizer: PreTrainedTokenizer,
    encode: Callable[..., Sequence[int]],
    calls: tuple[dict, ...],
    encoder: str,
    *,
    rendered: bool,
) -> None:
    """Raise if gigatoken's ``encoder``, called through ``encode``, and the HF tokenizer disagree on any probe's token
    IDs under any argument set in ``calls``; ``rendered`` probes a rendered conversation too."""
    with _truncation_and_padding_kept(tokenizer):
        for text in _equivalence_probes(tokenizer, rendered):
            for arguments in calls:
                expected = tokenizer(text, **arguments)["input_ids"]
                actual = list(encode(text, **arguments))
                if expected != actual:
                    raise ValueError(
                        f"gigatoken's {encoder} diverges from the HF tokenizer ({tokenizer.name_or_path}) on probe "
                        f"{text[:60]!r} ({arguments}): {expected[:10]}... != {actual[:10]}... "
                        f"This tokenizer is not gigatoken-compatible; use tokenizer_backend='hf'."
                    )


def _added_token_count(tokenizer: PreTrainedTokenizer) -> int | None:
    """How many added tokens a fast tokenizer holds, which adding one changes; ``None`` for a Python-backed one."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    return None if backend is None else len(backend.get_added_tokens_decoder())


class GigatokenTokenizerProxy:
    """Stand-in for an HF tokenizer encoding via gigatoken. Only ``__call__`` and :meth:`encode_batch_offsets` reach
    Rust, each through its own encoder, built and verified against the HF tokenizer at most once, by
    :func:`resolve_tokenizer_backend` or at its first use; ``__class__`` reports the wrapped type so ``isinstance``
    checks behave. Both encoders are dropped on pickling."""

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        if gigatoken is None:
            raise ImportError(
                "tokenizer_backend='gigatoken' requires the gigatoken package. "
                "Install the extra: uv pip install 'halo[gigatoken]'."
            )
        object.__setattr__(self, "_wrapped", tokenizer)
        object.__setattr__(self, "_encoder", None)
        object.__setattr__(self, "_compat", None)
        object.__setattr__(self, "_serialization", None)
        object.__setattr__(self, "_added_tokens", _added_token_count(tokenizer))

    @property
    def serialized(self) -> str:
        """:func:`serialized_tokenizer` of the wrapped tokenizer, taken once. Raises once the tokenizer has gained
        tokens since its backend was resolved, which neither encoder nor that serialization would know."""
        if _added_token_count(self._wrapped) != self._added_tokens:
            raise RuntimeError(
                f"{self._wrapped.name_or_path} gained tokens after its gigatoken backend was resolved. Resolve the "
                f"backend after the tokenizer's last added token."
            )
        if self._serialization is None:
            object.__setattr__(self, "_serialization", serialized_tokenizer(self._wrapped))
        return self._serialization

    def __call__(self, text: Any = None, **kwargs: Any) -> Any:
        return self._require_compat()(text, **kwargs)

    def encode_batch_offsets(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Every text's ids without special tokens: the ``len(texts) + 1`` row offsets and the flat ``uint32`` ids. One
        call per text, since gigatoken's batch call returns an awkward array, an import costing more than it saves."""
        encoder = self._require_encoder()
        pieces = [encoder.encode(text) for text in texts]
        offsets = np.zeros(len(pieces) + 1, dtype=np.int64)
        np.cumsum([len(piece) for piece in pieces], out=offsets[1:])
        return offsets, np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.uint32)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return type(self._wrapped)

    def __getattr__(self, name: str) -> Any:
        if name in _PROXY_ATTRIBUTES:
            raise AttributeError(name)
        return getattr(self._wrapped, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _PROXY_ATTRIBUTES:
            object.__setattr__(self, name, value)
        else:
            setattr(self._wrapped, name, value)

    def __len__(self) -> int:
        return len(self._wrapped)

    def __reduce__(self):
        return (GigatokenTokenizerProxy, (self._wrapped,))

    def _require_encoder(self) -> Any:
        if self._encoder is None:
            # A fast tokenizer builds from its serialization; gigatoken converts a Python one itself.
            if getattr(self._wrapped, "backend_tokenizer", None) is None:
                encoder = gigatoken.Tokenizer(self._wrapped)
            else:
                encoder = gigatoken.Tokenizer.from_json(self.serialized)
            _verify_equivalence(
                self._wrapped,
                lambda text, **_: encoder.encode(text).tolist(),
                ({"add_special_tokens": False},),
                "per-document encoder",
                rendered=False,
            )
            object.__setattr__(self, "_encoder", encoder)
        return self._encoder

    def _require_compat(self) -> Any:
        if self._compat is None:
            # From the tokenizer itself, whose named special tokens the HF-compatible call pads and converts with.
            compat = gigatoken.Tokenizer(self._wrapped).as_hf()
            _verify_equivalence(
                self._wrapped,
                lambda text, **call: compat(text, **call)["input_ids"],
                _CALL_PROBES,
                "per-text call",
                rendered=True,
            )
            object.__setattr__(self, "_compat", compat)
        return self._compat

    def _require(self, per_text: bool) -> None:
        """Build and verify the encoder a caller reads: the per-text call, or the per-document one of a raw-text bake."""
        if per_text:
            self._require_compat()
        else:
            self._require_encoder()


def tokenizer_backend_override() -> str | None:
    """``HALO_TOKENIZER_BACKEND``, which replaces every configured ``tokenizer_backend`` while set; ``None`` while
    unset or empty. An unknown backend raises."""
    name = "HALO_TOKENIZER_BACKEND"
    override = env_str(name) or None
    if override is not None and override not in TOKENIZER_BACKENDS:
        raise ValueError(f"{name}={override!r} names no tokenizer backend: use one of {TOKENIZER_BACKENDS}.")
    return override


def offer_encoder_build(tokenizer: PreTrainedTokenizer, backend: str, *, per_text: bool = True) -> None:
    """Offer the encoder :func:`resolve_tokenizer_backend` would build for these arguments to whichever caller waits
    on other work before that resolve (:func:`build_offered_encoder`). Builds nothing itself, and offers nothing
    under the "hf" backend or without the gigatoken package, whose absence the resolve reports."""
    if (tokenizer_backend_override() or backend) != "gigatoken" or gigatoken is None:
        return
    if type(tokenizer) is not GigatokenTokenizerProxy:
        _encoder_offers.append(_EncoderOffer(GigatokenTokenizerProxy(tokenizer), per_text))


def has_offered_encoder_build() -> bool:
    """Whether an encoder was offered that :func:`build_offered_encoder` has yet to build."""
    return bool(_encoder_offers) and _encoder_offers[0].pending


def build_offered_encoder() -> None:
    """Build and verify the offered encoder, once. A build that raises leaves the proxy without it, so the resolve
    builds it again and raises where a run without the offer does."""
    if not has_offered_encoder_build():
        return
    offer = _encoder_offers[0]
    offer.pending = False
    try:
        offer.proxy._require(offer.per_text)
    except Exception as exc:
        logger.debug("The encoder offered ahead failed to build (%s); the resolve builds it again.", exc)


def _take_offered_proxy(tokenizer: PreTrainedTokenizer) -> GigatokenTokenizerProxy | None:
    """The proxy offered for ``tokenizer``, withdrawn from the offer; ``None`` when none was, or when the tokenizer
    has gained tokens since, which the offered proxy's encoder would not know."""
    if not _encoder_offers or _encoder_offers[0].proxy._wrapped is not tokenizer:
        return None
    proxy = _encoder_offers.pop().proxy
    return proxy if _added_token_count(tokenizer) == proxy._added_tokens else None


def resolve_tokenizer_backend(
    tokenizer: PreTrainedTokenizer, backend: str, *, per_text: bool = True
) -> PreTrainedTokenizer:
    """Return the tokenizer to encode with under ``backend`` ("hf" passes through), or under
    :func:`tokenizer_backend_override` where it is set. A gigatoken encoder is verified against the HF tokenizer
    before it encodes: here the one the caller reads, the per-text call or with ``per_text=False`` the per-document
    encoder of a raw-text bake, so forked map workers inherit it built; the other at its first use. A proxy offered
    for this tokenizer (:func:`offer_encoder_build`) is the one returned, with whatever was built ahead."""
    override = tokenizer_backend_override()
    if override is not None and override != backend:
        logger.warning("HALO_TOKENIZER_BACKEND=%s replaces the configured tokenizer_backend=%s.", override, backend)
        backend = override
    if backend == "hf":
        return tokenizer
    if backend != "gigatoken":
        raise ValueError(f"Unknown tokenizer_backend {backend!r}; expected one of {TOKENIZER_BACKENDS}.")
    # type(), not isinstance(): the proxy spoofs __class__ to the wrapped type.
    if type(tokenizer) is GigatokenTokenizerProxy:
        proxy = tokenizer
    else:
        proxy = _take_offered_proxy(tokenizer)
        if proxy is None:
            proxy = GigatokenTokenizerProxy(tokenizer)
        logger.info(
            "Tokenizing with the gigatoken backend, each encoder verified against %s before its first use.",
            tokenizer.name_or_path,
        )
    proxy._require(per_text)
    return proxy


def install_processor_backend(processor: Any, backend: str) -> Any:
    """Install the ``backend`` tokenizer, or :func:`tokenizer_backend_override`'s, as ``processor.tokenizer`` on a VLM
    processor, which tokenizes internally."""
    if (tokenizer_backend_override() or backend) == "hf":
        return processor
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError(f"tokenizer_backend={backend!r} requires a processor with a .tokenizer attribute.")
    processor.tokenizer = resolve_tokenizer_backend(tokenizer, backend)
    return processor
