"""Pinned model weight revisions.

Every model download uses these revisions, so a push to a model repository
cannot silently change results. To update weights: upload them, set the new
commit SHA here, re-run the golden-value tests (tests/e2e/test_golden.py) and
re-baseline if the change is intended.
"""

# Aeon, CTransPath, marker classifier, Paladin (subtype-specific + ATS),
# model maps and metadata.
MODEL_REPO = "PDM-Group/paladin-aeon-models"
MODEL_REPO_REVISION = "2ea12a2701ca3e9de3034795f39ba8e8594a916e"

# Optimus tile encoder (loaded through timm; "@<revision>" pins it).
OPTIMUS_REPO = "bioptimus/H-optimus-0"
OPTIMUS_REVISION = "c0891d98f28e4c6554bae192a6ddd71751e0c03b"
OPTIMUS_MODEL_PATH = f"hf-hub:{OPTIMUS_REPO}@{OPTIMUS_REVISION}"
# Files timm's hf-hub loader reads for Optimus (pre-downloaded at startup).
OPTIMUS_FILES = ("config.json", "pytorch_model.bin")
