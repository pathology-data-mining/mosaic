"""Tests for mosaic.model_download Paladin download scope."""

from unittest.mock import patch

from mosaic import model_download


@patch("mosaic.model_download.set_data_directory")
@patch("mosaic.model_download.snapshot_download", return_value="/cache")
def test_default_downloads_only_paladin_dir(mock_snapshot, _mock_set_dir):
    """The web app's background download keeps fetching only paladin/*.pkl."""
    model_download.download_paladin_models()
    assert mock_snapshot.call_args.kwargs["allow_patterns"] == ["paladin/*.pkl"]


@patch("mosaic.model_download.set_data_directory")
@patch("mosaic.model_download.snapshot_download", return_value="/cache")
def test_include_all_downloads_redo_and_ats(mock_snapshot, _mock_set_dir):
    model_download.download_paladin_models(include_all=True)
    patterns = mock_snapshot.call_args.kwargs["allow_patterns"]
    assert set(patterns) == {"paladin/*.pkl", "paladin_redo/*.pkl", "paladin_ats/*.pkl"}


@patch("mosaic.model_download.download_paladin_models")
@patch("mosaic.model_download.download_core_models")
@patch("mosaic.model_download.download_metadata", return_value=({}, {}, []))
def test_cli_full_download_includes_all_paladin_models(
    _mock_meta, _mock_core, mock_paladin
):
    """--download-models-only / CLI runs must leave a complete cache so
    --skip-model-download and offline runs have every model the maps use."""
    model_download.download_and_process_models()
    mock_paladin.assert_called_once_with(include_all=True)
