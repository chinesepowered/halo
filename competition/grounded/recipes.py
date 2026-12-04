"""A recipe trained on rows a launcher uploads instead of the published dataset it names: the same YAML with its
dataset replaced by one local file, which the launcher writes beside the rows and trains on from the checkout root."""

import yaml


def with_local_data(recipe: str, data_path: str) -> str:
    """``recipe`` (YAML text) with its dataset replaced by the one local file ``data_path``, every other field kept."""
    config = yaml.safe_load(recipe)
    if "dataset" not in config:
        raise ValueError("the recipe names no dataset to replace")
    return yaml.safe_dump({**config, "dataset": [data_path]}, sort_keys=False)
