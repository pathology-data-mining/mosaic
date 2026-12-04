"""Every model download must be pinned to a revision."""

import re
from pathlib import Path
from unittest.mock import patch

from mosaic import model_download
from mosaic.model_versions import (
    MODEL_REPO,
    MODEL_REPO_REVISION,
    OPTIMUS_MODEL_PATH,
    OPTIMUS_REVISION,
)

SRC = Path(__file__).resolve().parent.parent / "src" / "mosaic"


def test_revisions_are_full_shas():
    assert re.fullmatch(r"[0-9a-f]{40}", MODEL_REPO_REVISION)
    assert re.fullmatch(r"[0-9a-f]{40}", OPTIMUS_REVISION)
    assert OPTIMUS_MODEL_PATH.endswith(f"@{OPTIMUS_REVISION}")


@patch("mosaic.model_download.set_data_directory")
@patch("mosaic.model_download.snapshot_download", return_value="/cache")
def test_snapshot_downloads_pass_revision(mock_snapshot, _set_dir):
    (
        model_download.download_metadata.__wrapped__
        if hasattr(model_download.download_metadata, "__wrapped__")
        else None
    )
    model_download.download_paladin_models(include_all=True)
    for call in mock_snapshot.call_args_list:
        assert call.kwargs["repo_id"] == MODEL_REPO
        assert call.kwargs["revision"] == MODEL_REPO_REVISION


def test_no_unpinned_model_references_in_source():
    """Model repos may only be named via mosaic.model_versions."""
    offenders = []
    for path in SRC.rglob("*.py"):
        if path.name == "model_versions.py":
            continue
        text = path.read_text()
        for needle in ('"PDM-Group/paladin-aeon-models"', '"hf-hub:bioptimus/'):
            if needle in text:
                offenders.append(f"{path.relative_to(SRC)}: {needle}")
    assert not offenders, offenders


def test_paladin_on_demand_download_passes_revision(tmp_path, monkeypatch):
    from mosaic import model_manager

    hub = tmp_path / "hub"
    snapshot = hub / "models--org--repo" / "snapshots" / "abc"
    monkeypatch.setattr(model_manager, "get_data_directory", lambda: snapshot)
    cache = model_manager.ModelCache.__new__(model_manager.ModelCache)
    cache.aggressive_memory_mgmt = True
    cache.paladin_models = {}
    cache.device = "cpu"
    with patch(
        "huggingface_hub.hf_hub_download", side_effect=RuntimeError("stop")
    ) as dl:
        try:
            model_manager.load_paladin_model_for_inference(
                cache, snapshot / "paladin_ats" / "x.pkl"
            )
        except RuntimeError:
            pass
    assert dl.call_args.kwargs["revision"] == MODEL_REPO_REVISION
    # The HF cache root, not the repo folder (which nests a second cache).
    assert Path(dl.call_args.kwargs["cache_dir"]) == hub
    assert dl.call_args.kwargs["filename"] == "paladin_ats/x.pkl"


@patch("mosaic.model_download.set_data_directory")
@patch("mosaic.model_download.snapshot_download", return_value="/cache")
@patch("mosaic.model_download.hf_hub_download")
def test_optimus_predownload_fetches_pinned_files_without_building(
    mock_file, _snapshot, _set_dir
):
    """Building the 1.1B-parameter model just to warm the cache held ~9 GB."""
    from mosaic.model_versions import OPTIMUS_FILES, OPTIMUS_REPO

    with patch("mussel.models.get_model_factory") as factory:
        model_download.download_core_models()
    factory.assert_not_called()
    fetched = {c.kwargs["filename"] for c in mock_file.call_args_list}
    assert fetched == set(OPTIMUS_FILES)
    for call in mock_file.call_args_list:
        assert call.kwargs["repo_id"] == OPTIMUS_REPO
        assert call.kwargs["revision"] == OPTIMUS_REVISION
