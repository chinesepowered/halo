"""Where this entry's data is published: the Hugging Face dataset and the revision every pinned default reads."""

DATASET_REPO = "chinesepowered-nelson/halo-grounded-cite-or-abstain"
DATASET_REVISION = "77c1a0520943db395402d47a0991d04abde06067"


def dataset_file(path: str) -> str:
    """The hf:// path of ``path`` in the dataset at the pinned revision."""
    return f"hf://datasets/{DATASET_REPO}@{DATASET_REVISION}/{path}"
