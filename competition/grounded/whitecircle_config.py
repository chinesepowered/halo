"""Write the filled White Circle rewards config: grpo-rewards-whitecircle.yaml with each term's environment_id, region
and policy ids taken from the block `halo run create-whitecircle-policies` printed (saved to a file), matched by term
name. The filled copy names the environment, so it belongs outside the repository."""

import argparse
import logging
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

TEMPLATE = Path(__file__).with_name("grpo-rewards-whitecircle.yaml")
_FILLED_KEYS = ("environment_id", "region", "policies", "checklist")


def fill_rewards(template: dict, printed: dict) -> dict:
    """``template`` with every term's environment, region and policy ids replaced by those of the printed term of the
    same name. Raises when a term has no printed counterpart, or lists another number of policies than it prints:
    the printed block is then from another policy file."""
    printed_terms = {term["name"]: term for term in printed["rewards"]}
    filled = []
    for term in template["rewards"]:
        source = printed_terms.get(term["name"])
        if source is None:
            raise ValueError(f"the printed block has no term named {term['name']!r}; it names {sorted(printed_terms)}")
        for field in ("policies", "checklist"):
            if len(term.get(field, [])) != len(source.get(field, [])):
                raise ValueError(
                    f"term {term['name']!r} lists {len(term.get(field, []))} {field} and the printed block "
                    f"{len(source.get(field, []))}: print the block from whitecircle_policies.json"
                )
        kept = {key: value for key, value in term.items() if key not in _FILLED_KEYS}
        filled.append(kept | {key: source[key] for key in _FILLED_KEYS if key in source})
    return {**template, "rewards": filled}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--printed", required=True, help="the rewards block create-whitecircle-policies printed")
    parser.add_argument("--template", default=str(TEMPLATE), help="the rewards YAML to fill")
    parser.add_argument("--out", required=True, help="filled rewards YAML to write, outside the repository")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    template = yaml.safe_load(Path(args.template).read_text(encoding="utf-8"))
    printed = yaml.safe_load(Path(args.printed).read_text(encoding="utf-8"))
    filled = fill_rewards(template, printed)
    Path(args.out).write_text(yaml.safe_dump(filled, sort_keys=False), encoding="utf-8")
    logger.info("wrote %s: %d term(s)", args.out, len(filled["rewards"]))


if __name__ == "__main__":
    main()
