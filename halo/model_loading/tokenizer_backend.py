"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default), or ``gigatoken`` (optional extra), a proxy
encoding through gigatoken's Rust encoder after verifying on a probe set that both produce identical ids. Also the
``HALO_TOKENIZER_BACKEND`` override, and the guard that hands an HF tokenizer back with its truncation and padding."""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np

from halo.env import env_str

if TYPE_CHECKING:
    from collections.abc import Iterator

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


# The proxy's own attributes; every other name reads and writes the wrapped tokenizer.
_PROXY_ATTRIBUTES = ("_wrapped", "_backend", "_compat")


def _equivalence_probes(tokenizer: PreTrainedTokenizer) -> list[str]:
    probes = list(_PROBE_TEXTS)
    special_tokens = [tok for tok in tokenizer.all_special_tokens if isinstance(tok, str)]
    if special_tokens:
        probes.append(" text between ".join(special_tokens[:_MAX_SPECIAL_TOKEN_PROBES]))
    if getattr(tokenizer, "chat_template", None):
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
def truncation_and_padding_kept(tokenizer: PreTrainedTokenizer) -> Iterator[None]:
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


def _verify_call_equivalence(tokenizer: PreTrainedTokenizer, compat: Any) -> None:
    """Raise if gigatoken's HF-compatible call and the HF tokenizer disagree on any probe's token IDs, untruncated or
    truncated."""
    with truncation_and_padding_kept(tokenizer):
        for text in _equivalence_probes(tokenizer):
            for add_special_tokens in (False, True):
                for extra in ({}, {"truncation": True, "max_length": _TRUNCATION_PROBE_LENGTH}):
                    expected = tokenizer(text, add_special_tokens=add_special_tokens, **extra)["input_ids"]
                    actual = list(compat(text, add_special_tokens=add_special_tokens, **extra)["input_ids"])
                    if expected != actual:
                        raise ValueError(
                            f"gigatoken backend diverges from the HF tokenizer "
                            f"({tokenizer.name_or_path}) on probe {text[:60]!r} "
                            f"(add_special_tokens={add_special_tokens}, {extra or 'untruncated'}): "
                            f"{expected[:10]}... != {actual[:10]}... "
                            f"This tokenizer is not gigatoken-compatible; use tokenizer_backend='hf'."
                        )


def _verify_batch_equivalence(tokenizer: PreTrainedTokenizer, encode_batch_offsets: Any) -> None:
    """Raise if gigatoken's per-document encoder and the HF tokenizer disagree on any probe's token IDs."""
    probes = _equivalence_probes(tokenizer)
    offsets, ids = encode_batch_offsets(probes)
    with truncation_and_padding_kept(tokenizer):
        for index, text in enumerate(probes):
            expected = tokenizer(text, add_special_tokens=False)["input_ids"]
            actual = ids[offsets[index] : offsets[index + 1]].tolist()
            if expected != actual:
                raise ValueError(
                    f"gigatoken's per-document encoder diverges from the HF tokenizer ({tokenizer.name_or_path}) "
                    f"on probe {text[:60]!r}: {expected[:10]}... != {actual[:10]}... "
                    f"This tokenizer is not gigatoken-compatible; use tokenizer_backend='hf'."
                )


def _rebuild_proxy(tokenizer: Any) -> GigatokenTokenizerProxy:
    """Unpickle hook: recreate the proxy with the Rust backend dropped (rebuilt lazily)."""
    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tokenizer)
    object.__setattr__(proxy, "_backend", None)
    object.__setattr__(proxy, "_compat", None)
    return proxy


class GigatokenTokenizerProxy:
    """Stand-in for an HF tokenizer encoding via gigatoken. Only ``__call__`` and :meth:`encode_batch_offsets` reach
    Rust; ``__class__`` reports the wrapped type so ``isinstance`` checks behave. The backend is dropped on pickling
    and rebuilt lazily in map workers, and the HF-compatible encoder behind ``__call__`` is built and verified at most
    once, by :func:`resolve_tokenizer_backend` or at its first call."""

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        if gigatoken is None:
            raise ImportError(
                "tokenizer_backend='gigatoken' requires the gigatoken package. "
                "Install the extra: uv pip install 'halo[gigatoken]'."
            )
        object.__setattr__(self, "_wrapped", tokenizer)
        object.__setattr__(self, "_backend", gigatoken.Tokenizer(tokenizer))
        object.__setattr__(self, "_compat", None)

    def _require_backend(self) -> Any:
        if self._backend is None:
            object.__setattr__(self, "_backend", gigatoken.Tokenizer(self._wrapped))
        return self._backend

    def _require_compat(self) -> Any:
        if self._compat is None:
            compat = self._require_backend().as_hf()
            _verify_call_equivalence(self._wrapped, compat)
            object.__setattr__(self, "_compat", compat)
        return self._compat

    def __call__(self, text: Any = None, **kwargs: Any) -> Any:
        return self._require_compat()(text, **kwargs)

    def encode_batch_offsets(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Every text's ids without special tokens: the ``len(texts) + 1`` row offsets and the flat ``uint32`` ids.
        One call per text, since gigatoken's batch call returns an awkward array, an import that costs more than it
        saves."""
        backend = self._require_backend()
        pieces = [backend.encode(text) for text in texts]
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
        return (_rebuild_proxy, (self._wrapped,))


def tokenizer_backend_override() -> str | None:
    """``HALO_TOKENIZER_BACKEND``, which replaces every configured ``tokenizer_backend`` while set; ``None`` while unset
    or empty. An unknown backend raises."""
    name = "HALO_TOKENIZER_BACKEND"
    override = env_str(name) or None
    if override is not None and override not in TOKENIZER_BACKENDS:
        raise ValueError(f"{name}={override!r} names no tokenizer backend: use one of {TOKENIZER_BACKENDS}.")
    return override


def resolve_tokenizer_backend(
    tokenizer: PreTrainedTokenizer, backend: str, *, per_text: bool = True
) -> PreTrainedTokenizer:
    """Return the tokenizer to encode with under ``backend`` ("hf" passes through), or under
    :func:`tokenizer_backend_override` where it is set. A gigatoken encoder is verified against the HF tokenizer
    before it encodes: the batch encoder here, and the per-text call here too unless ``per_text=False`` defers it to
    its first call."""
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
        return tokenizer
    proxy = GigatokenTokenizerProxy(tokenizer)
    _verify_batch_equivalence(tokenizer, proxy.encode_batch_offsets)
    if per_text:
        proxy._require_compat()
    logger.info(
        "Tokenizing with the gigatoken backend, each encoder verified against %s before its first use.",
        tokenizer.name_or_path,
    )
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
