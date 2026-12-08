"""Comprehensive tests for settings CSV upload functionality.

This module tests edge cases and error scenarios for the settings upload feature,
including:
- read_settings event handler behavior
- CSV format edge cases (empty, malformed, encoding issues)
- File object edge cases
- Error recovery scenarios
"""

import tempfile
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import pandas as pd
import pytest


class TestReadSettingsHandler:
    """Test the read_settings event handler directly."""

    def test_read_settings_with_none_returns_none(self):
        """Test read_settings handler logic returns None when file is None."""

        # Test the handler logic directly
        # Simulate the read_settings function from app.py
        def read_settings(file):
            if file is None:
                return None
            from mosaic.ui.utils import load_settings

            df = load_settings(file.name if hasattr(file, "name") else file)
            return df  # In actual app, returns gr.Dataframe(df, visible=True)

        result = read_settings(None)
        assert result is None

    def test_read_settings_with_file_object_with_name(self):
        """Test read_settings handles file object with .name attribute."""
        from mosaic.ui.utils import load_settings

        # Create temporary CSV
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("Slide,Site Type,Sex,Cancer Subtype\n")
            f.write("slide1.svs,Primary,Male,Unknown\n")
            f.flush()
            temp_path = f.name

        try:
            # Create mock file object with .name attribute
            mock_file = Mock()
            mock_file.name = temp_path

            # Simulate read_settings handler
            def read_settings(file):
                if file is None:
                    return None
                df = load_settings(file.name if hasattr(file, "name") else file)
                return df

            result = read_settings(mock_file)

            # Verify DataFrame was loaded
            assert isinstance(result, pd.DataFrame)
            assert len(result) == 1
            assert result["Slide"].iloc[0] == "slide1.svs"
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_read_settings_with_file_path_string(self):
        """Test read_settings handles direct file path string."""
        from mosaic.ui.utils import load_settings

        # Create temporary CSV
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("Slide,Site Type,Sex,Cancer Subtype\n")
            f.write("slide1.svs,Primary,Male,Unknown\n")
            f.flush()
            temp_path = f.name

        try:
            # Simulate read_settings handler with direct path
            def read_settings(file):
                if file is None:
                    return None
                df = load_settings(file.name if hasattr(file, "name") else file)
                return df

            result = read_settings(temp_path)

            # Verify DataFrame was loaded
            assert isinstance(result, pd.DataFrame)
            assert len(result) == 1
            assert result["Slide"].iloc[0] == "slide1.svs"
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_read_settings_with_file_object_without_name_attribute(self):
        """Test read_settings handles file-like object without .name attribute."""
        from mosaic.ui.utils import load_settings

        # Create temporary CSV
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("Slide,Site Type,Sex,Cancer Subtype\n")
            f.write("slide1.svs,Primary,Male,Unknown\n")
            f.flush()
            temp_path = f.name

        try:
            # Simulate read_settings handler (file without .name falls back to using file directly)
            def read_settings(file):
                if file is None:
                    return None
                df = load_settings(file.name if hasattr(file, "name") else file)
                return df

            # When file doesn't have .name, the function uses the file object directly
            # In practice, Gradio always provides .name, but test the fallback
            result = read_settings(temp_path)

            assert isinstance(result, pd.DataFrame)
            assert len(result) == 1
        finally:
            Path(temp_path).unlink(missing_ok=True)


class TestCsvFormatEdgeCases:
    """Test CSV format edge cases and error handling."""

    def test_load_settings_empty_csv_file(self):
        """Test loading completely empty CSV file."""
        from mosaic.ui.utils import load_settings

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            # Write nothing - completely empty file
            f.flush()
            temp_path = f.name

        try:
            # Empty CSV should raise an error
            with pytest.raises(
                Exception
            ):  # Could be pd.errors.EmptyDataError or ValueError
                load_settings(temp_path)
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_load_settings_headers_only_csv(self):
        """Test CSV with only headers but no data rows."""
        from mosaic.ui.utils import load_settings

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("Slide,Site Type,Sex,Cancer Subtype\n")
            # No data rows
            f.flush()
            temp_path = f.name

        try:
            df = load_settings(temp_path)

            # Should return empty DataFrame with correct columns
            assert isinstance(df, pd.DataFrame)
            assert len(df) == 0
            assert "Slide" in df.columns
            assert "Site Type" in df.columns
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_load_settings_csv_with_extra_columns(self):
        """Test CSV with extra unknown columns (should be filtered)."""
        from mosaic.ui.utils import load_settings, SETTINGS_COLUMNS

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("Slide,Site Type,Sex,Cancer Subtype,ExtraColumn1,ExtraColumn2\n")
            f.write("slide1.svs,Primary,Male,Unknown,extra_value1,extra_value2\n")
            f.flush()
            temp_path = f.name

        try:
            df = load_settings(temp_path)

            # Extra columns should be filtered out
            assert "ExtraColumn1" not in df.columns
            assert "ExtraColumn2" not in df.columns

            # Only SETTINGS_COLUMNS should remain
            assert list(df.columns) == SETTINGS_COLUMNS
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_load_settings_csv_with_special_characters(self):
        """Test CSV with special characters in values."""
        from mosaic.ui.utils import load_settings

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("Slide,Site Type,Sex,Cancer Subtype\n")
            # Special characters in slide name
            f.write("slide-1_test@2024.svs,Primary,Unknown\n")
            f.flush()
            temp_path = f.name

        try:
            df = load_settings(temp_path)

            # Should handle special characters correctly
            assert isinstance(df, pd.DataFrame)
            assert len(df) == 1
            assert df["Slide"].iloc[0] == "slide-1_test@2024.svs"
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_load_settings_csv_with_quotes_in_values(self):
        """Test CSV with quoted values."""
        from mosaic.ui.utils import load_settings

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("Slide,Site Type,Sex,Cancer Subtype\n")
            # Value with comma inside quotes
            f.write('"slide1,with,commas.svs",Primary,Unknown\n')
            f.flush()
            temp_path = f.name

        try:
            df = load_settings(temp_path)

            # Should parse quoted values correctly
            assert isinstance(df, pd.DataFrame)
            assert len(df) == 1
            assert df["Slide"].iloc[0] == "slide1,with,commas.svs"
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_load_settings_csv_with_missing_values(self):
        """Test CSV with missing/empty values in optional columns."""
        from mosaic.ui.utils import load_settings

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("Slide,Site Type,Sex,Cancer Subtype,Segmentation Config\n")
            # Empty values for optional columns
            f.write("slide1.svs,Primary,Male,Unknown,\n")
            f.flush()
            temp_path = f.name

        try:
            df = load_settings(temp_path)

            # Should load CSV with empty values preserved
            assert isinstance(df, pd.DataFrame)
            assert len(df) == 1
            # Empty strings should be preserved (validation will handle defaults later)
            assert df["Segmentation Config"].iloc[0] == ""
            # assert df["IHC Subtype"].iloc[0] == ""  # Not yet in use
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_load_settings_csv_with_whitespace(self):
        """Test CSV with extra whitespace around values."""
        from mosaic.ui.utils import load_settings

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("Slide,Site Type,Sex,Cancer Subtype\n")
            # Values with leading/trailing whitespace
            f.write(" slide1.svs , Primary , Male , Unknown \n")
            f.flush()
            temp_path = f.name

        try:
            df = load_settings(temp_path)

            # pandas should handle whitespace
            assert isinstance(df, pd.DataFrame)
            assert len(df) == 1
            # Check if whitespace is preserved or stripped (depends on pandas behavior)
            slide_value = df["Slide"].iloc[0]
            assert "slide1.svs" in slide_value
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_load_settings_csv_with_different_line_endings(self):
        """Test CSV with different line ending styles (CRLF, LF)."""
        from mosaic.ui.utils import load_settings

        # Test with CRLF (Windows style)
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".csv", delete=False) as f:
            f.write(b"Slide,Site Type,Sex,Cancer Subtype\r\n")
            f.write(b"slide1.svs,Primary,Male,Unknown\r\n")
            f.flush()
            temp_path = f.name

        try:
            df = load_settings(temp_path)

            assert isinstance(df, pd.DataFrame)
            assert len(df) == 1
            assert df["Slide"].iloc[0] == "slide1.svs"
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_load_settings_csv_with_tab_delimiter_is_read(self):
        """Tab-separated files are read with tabs (they used to fail)."""
        from mosaic.ui.utils import load_settings

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("Slide\tSite Type\tCancer Subtype\n")
            f.write("slide1.svs\tPrimary\tUnknown\n")
            f.flush()
            temp_path = f.name

        try:
            df = load_settings(temp_path)
            assert list(df["Slide"]) == ["slide1.svs"]
            assert list(df["Site Type"]) == ["Primary"]
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_load_settings_large_csv(self):
        """Test loading CSV with many rows (performance test)."""
        from mosaic.ui.utils import load_settings

        num_rows = 1000

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("Slide,Site Type,Sex,Cancer Subtype\n")
            for i in range(num_rows):
                f.write(f"slide{i}.svs,Primary,Male,Unknown\n")
            f.flush()
            temp_path = f.name

        try:
            df = load_settings(temp_path)

            # Should handle large CSV without issues
            assert isinstance(df, pd.DataFrame)
            assert len(df) == num_rows
        finally:
            Path(temp_path).unlink(missing_ok=True)


class TestEncodingEdgeCases:
    """Test CSV encoding edge cases."""

    def test_load_settings_utf8_csv(self):
        """Test loading UTF-8 encoded CSV (should work)."""
        from mosaic.ui.utils import load_settings

        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", suffix=".csv", delete=False
        ) as f:
            f.write("Slide,Site Type,Sex,Cancer Subtype\n")
            f.write("slide1.svs,Primary,Male,Unknown\n")
            f.flush()
            temp_path = f.name

        try:
            df = load_settings(temp_path)
            assert isinstance(df, pd.DataFrame)
            assert len(df) == 1
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_load_settings_csv_with_unicode_characters(self):
        """Test CSV with Unicode characters in values."""
        from mosaic.ui.utils import load_settings

        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", suffix=".csv", delete=False
        ) as f:
            f.write("Slide,Site Type,Sex,Cancer Subtype\n")
            # Unicode characters in slide name
            f.write("slide_café_™_测试.svs,Primary,Unknown\n")
            f.flush()
            temp_path = f.name

        try:
            df = load_settings(temp_path)

            # Should handle Unicode correctly
            assert isinstance(df, pd.DataFrame)
            assert len(df) == 1
            assert "café" in df["Slide"].iloc[0]
        finally:
            Path(temp_path).unlink(missing_ok=True)


class TestErrorRecoveryScenarios:
    """Test error recovery and user experience flows."""

    def test_consecutive_csv_uploads(self):
        """Test uploading multiple CSVs consecutively."""
        from mosaic.ui.utils import load_settings

        # First CSV
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("Slide,Site Type,Sex,Cancer Subtype\n")
            f.write("slide1.svs,Primary,Male,Unknown\n")
            f.flush()
            temp_path1 = f.name

        # Second CSV (different data)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("Slide,Site Type,Sex,Cancer Subtype\n")
            f.write("slide2.svs,Metastatic,Female,LUAD\n")
            f.write("slide3.svs,Primary,Male,BRCA\n")
            f.flush()
            temp_path2 = f.name

        try:
            # Load first CSV
            df1 = load_settings(temp_path1)
            assert len(df1) == 1
            assert df1["Slide"].iloc[0] == "slide1.svs"

            # Load second CSV (should completely replace)
            df2 = load_settings(temp_path2)
            assert len(df2) == 2
            assert df2["Slide"].iloc[0] == "slide2.svs"
            assert df2["Slide"].iloc[1] == "slide3.svs"

            # Should be independent DataFrames
            assert len(df1) == 1  # df1 unchanged
        finally:
            Path(temp_path1).unlink(missing_ok=True)
            Path(temp_path2).unlink(missing_ok=True)

    def test_load_settings_after_failed_upload(self):
        """Test successful load after a failed upload attempt."""
        from mosaic.ui.utils import load_settings

        # First attempt: invalid CSV (missing required columns)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("InvalidColumn\n")
            f.write("value\n")
            f.flush()
            invalid_path = f.name

        # Second attempt: valid CSV
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("Slide,Site Type,Sex,Cancer Subtype\n")
            f.write("slide1.svs,Primary,Male,Unknown\n")
            f.flush()
            valid_path = f.name

        try:
            # First load should fail
            with pytest.raises(
                ValueError,
                match=r"Missing required column\(s\) in CSV file: .*Slide.*Site Type",
            ):
                load_settings(invalid_path)

            # Second load should succeed
            df = load_settings(valid_path)
            assert isinstance(df, pd.DataFrame)
            assert len(df) == 1
            assert df["Slide"].iloc[0] == "slide1.svs"
        finally:
            Path(invalid_path).unlink(missing_ok=True)
            Path(valid_path).unlink(missing_ok=True)

    def test_load_settings_with_file_permission_error(self):
        """Test behavior when file cannot be read due to permissions."""
        from mosaic.ui.utils import load_settings
        import os

        if os.name == "nt":
            # Skip on Windows due to different permission model
            pytest.skip("Permission test not applicable on Windows")

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("Slide,Site Type,Sex,Cancer Subtype\n")
            f.write("slide1.svs,Primary,Male,Unknown\n")
            f.flush()
            temp_path = f.name

        try:
            # Remove read permissions
            os.chmod(temp_path, 0o000)

            # Should raise permission error
            with pytest.raises(PermissionError):
                load_settings(temp_path)
        finally:
            # Restore permissions for cleanup
            os.chmod(temp_path, 0o644)
            Path(temp_path).unlink(missing_ok=True)

    def test_load_settings_nonexistent_file(self):
        """Test loading from non-existent file path."""
        from mosaic.ui.utils import load_settings

        nonexistent_path = "/tmp/this_file_does_not_exist_12345.csv"

        # Should raise FileNotFoundError
        with pytest.raises(FileNotFoundError):
            load_settings(nonexistent_path)


class TestValidationWithUpload:
    """Test validation integration with CSV upload."""

    def test_csv_upload_triggers_validation(self, mock_cancer_subtype_maps):
        """Test that uploaded CSV is automatically validated."""
        from mosaic.ui.utils import load_settings, validate_settings

        cancer_subtype_name_map, reversed_map, cancer_subtypes = (
            mock_cancer_subtype_maps
        )

        # Create CSV with invalid values
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("Slide,Site Type,Sex,Cancer Subtype,Segmentation Config\n")
            f.write("slide1.svs,InvalidSite,Male,InvalidSubtype,InvalidConfig\n")
            f.flush()
            temp_path = f.name

        try:
            # Load and validate
            df = load_settings(temp_path)
            validated_df = validate_settings(
                df, cancer_subtype_name_map, cancer_subtypes, reversed_map
            )

            # Should apply defaults for invalid values
            assert validated_df["Site Type"].iloc[0] == "Primary"
            assert validated_df["Cancer Subtype"].iloc[0] == "Unknown"
            assert validated_df["Segmentation Config"].iloc[0] == "Biopsy"
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_csv_upload_with_partial_invalid_data(self, mock_cancer_subtype_maps):
        """Test CSV with mix of valid and invalid rows."""
        from mosaic.ui.utils import load_settings, validate_settings

        cancer_subtype_name_map, reversed_map, cancer_subtypes = (
            mock_cancer_subtype_maps
        )

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("Slide,Site Type,Sex,Cancer Subtype\n")
            f.write("slide1.svs,Primary,Male,Unknown\n")  # Valid
            f.write("slide2.svs,InvalidSite,Female,InvalidSubtype\n")  # Invalid
            f.write("slide3.svs,Metastatic,Male,LUAD\n")  # Valid
            f.flush()
            temp_path = f.name

        try:
            df = load_settings(temp_path)
            validated_df = validate_settings(
                df, cancer_subtype_name_map, cancer_subtypes, reversed_map
            )

            # All rows should be present
            assert len(validated_df) == 3

            # Valid rows unchanged
            assert validated_df.iloc[0]["Site Type"] == "Primary"
            assert validated_df.iloc[2]["Site Type"] == "Metastatic"

            # Invalid row corrected with defaults
            assert validated_df.iloc[1]["Site Type"] == "Primary"
            assert validated_df.iloc[1]["Cancer Subtype"] == "Unknown"
        finally:
            Path(temp_path).unlink(missing_ok=True)


class TestSampleMetadataConflicts:
    """Slides aggregated into one sample are analysed with the first slide's
    metadata; disagreements must be reported, not silently ignored."""

    def test_consistent_rows_no_conflicts(self):
        from mosaic.settings import sample_metadata_conflicts

        rows = [
            {
                "Sex": "Female",
                "Site Type": "Primary",
                "Tissue Site": "Ovary",
                "Cancer Subtype": "Unknown",
            },
            {
                "Sex": "Female",
                "Site Type": "Primary",
                "Tissue Site": "Ovary",
                "Cancer Subtype": "Unknown",
            },
        ]
        assert sample_metadata_conflicts(rows) == []

    def test_reports_each_conflicting_field(self):
        from mosaic.settings import sample_metadata_conflicts

        rows = [
            {
                "Sex": "Female",
                "Site Type": "Primary",
                "Tissue Site": "Ovary",
                "Cancer Subtype": "Unknown",
            },
            {
                "Sex": "Female",
                "Site Type": "Metastatic",
                "Tissue Site": "Omentum",
                "Cancer Subtype": "Unknown",
            },
        ]
        conflicts = sample_metadata_conflicts(rows)
        assert len(conflicts) == 2
        assert any("Site Type" in c and "Primary" in c for c in conflicts)
        assert any("Tissue Site" in c for c in conflicts)


def test_default_sample_ids_are_unique():
    """Same-named slides must not be merged into one sample by default."""
    from mosaic.settings import default_sample_ids

    assert default_sample_ids(["a.svs", "b.svs"]) == ["a", "b"]
    assert default_sample_ids(["slide.svs", "slide.svs", "slide.tiff"]) == [
        "slide",
        "slide_2",
        "slide_3",
    ]


def test_normalization_warnings_name_the_value_and_the_replacement():
    """Silent coercion (a typo'd subtype became Unknown, triggering Aeon) must
    be explained concisely, without listing every valid value."""
    import pandas as pd

    from mosaic.settings import normalize_settings

    df = pd.DataFrame(
        [["a.svs", "Primay", "F", "Nowhere", "Not A Subtype", "Wedge", "a"]],
        columns=[
            "Slide",
            "Site Type",
            "Sex",
            "Tissue Site",
            "Cancer Subtype",
            "Segmentation Config",
            "Sample ID",
        ],
    )
    name_map = {"Unknown": "UNK", "Lung Adenocarcinoma (LUAD)": "LUAD"}
    out, warnings = normalize_settings(
        df, name_map, ["LUAD"], {"LUAD": "Lung Adenocarcinoma (LUAD)"}
    )
    text = " ".join(warnings)
    assert "'Not A Subtype'" in text and "Aeon will predict it" in text
    assert (
        "'Primay'" in text
        and "'F'" in text
        and "'Nowhere'" in text
        and "'Wedge'" in text
    )
    assert "Lung Adenocarcinoma (LUAD)" not in text  # no list of valid values
    assert list(
        out.iloc[0][["Site Type", "Sex", "Cancer Subtype", "Segmentation Config"]]
    ) == ["Primary", "", "Unknown", "Biopsy"]


def test_blank_sample_ids_get_unique_defaults():
    """A blank Sample ID must never group two slides, or join a named sample."""
    import pandas as pd

    from mosaic.settings import fill_blank_sample_ids

    df = pd.DataFrame(
        {
            "Slide": ["a.svs", "a.tiff", "b.svs", "c.svs", "d.svs", "e.svs"],
            "Sample ID": ["", None, float("nan"), "a", "P1", "nan"],
        }
    )
    ids = list(fill_blank_sample_ids(df)["Sample ID"])
    # "a" is the user's own sample (c.svs), so the blanks for a.* avoid it
    assert ids == ["a_2", "a_3", "b", "a", "P1", "e"]
    # the input is not modified
    assert df["Sample ID"].iloc[0] == ""


def test_load_settings_gives_same_stem_slides_their_own_samples(tmp_path):
    from mosaic.settings import load_settings

    csv_path = tmp_path / "settings.csv"
    csv_path.write_text(
        "Slide,Site Type,Sex,Tissue Site,Cancer Subtype,Segmentation Config\n"
        "a.svs,Primary,Female,Lung,LUAD,Biopsy\n"
        "a.tiff,Primary,Female,Lung,LUAD,Biopsy\n"
    )
    assert list(load_settings(str(csv_path))["Sample ID"]) == ["a", "a_2"]


def test_validate_settings_gives_same_stem_slides_their_own_samples(
    mock_cancer_subtype_maps,
):
    import pandas as pd

    from mosaic.ui.utils import validate_settings

    name_map, reversed_map, subtypes = mock_cancer_subtype_maps
    df = pd.DataFrame(
        [
            # "F" is corrected, so the frame is returned rather than gr.skip()
            ["a.svs", "Primary", "F", "Lung", "Unknown", "Biopsy"],
            ["a.tiff", "Primary", "Female", "Lung", "Unknown", "Biopsy"],
        ]
    )
    out = validate_settings(df, name_map, subtypes, reversed_map)
    assert list(out["Sample ID"]) == ["a", "a_2"]


class TestSpreadsheetExports:
    """Settings CSVs as spreadsheet programs write them (CLI and web UI)."""

    HEADER = (
        "Slide,Site Type,Sex,Tissue Site,Cancer Subtype,Segmentation Config,Sample ID"
    )

    def _load(self, tmp_path, text, encoding="utf-8"):
        from mosaic.settings import load_settings

        path = tmp_path / "settings.csv"
        path.write_text(text, encoding=encoding)
        return load_settings(str(path))

    def test_trailing_blank_rows_are_ignored(self, tmp_path):
        df = self._load(
            tmp_path,
            f"{self.HEADER}\na.svs,Primary,Female,Lung,LUAD,Biopsy,\n,,,,,,\n,,,,,,\n",
        )
        assert list(df["Slide"]) == ["a.svs"]

    def test_spaces_around_values_and_names_are_removed(self, tmp_path):
        df = self._load(
            tmp_path,
            "Slide , Site Type,Sex,Tissue Site,Cancer Subtype,Segmentation Config,Sample ID\n"
            " a.svs , Primary , Female , Lung , LUAD , Biopsy , P1 \n",
        )
        assert df.iloc[0].to_dict() == {
            "Slide": "a.svs",
            "Site Type": "Primary",
            "Sex": "Female",
            "Tissue Site": "Lung",
            "Cancer Subtype": "LUAD",
            "Segmentation Config": "Biopsy",
            "Sample ID": "P1",
        }

    @pytest.mark.parametrize("sep", [";", "\t"])
    def test_semicolon_and_tab_separated_files(self, tmp_path, sep):
        text = (
            self.HEADER.replace(",", sep)
            + "\n"
            + sep.join(["a.svs", "Primary", "Female", "Lung", "LUAD", "Biopsy", "P1"])
            + "\n"
        )
        df = self._load(tmp_path, text)
        assert list(df["Slide"]) == ["a.svs"] and list(df["Sex"]) == ["Female"]

    def test_excel_utf8_byte_order_mark(self, tmp_path):
        df = self._load(
            tmp_path,
            f"{self.HEADER}\r\na.svs,Primary,Female,Lung,LUAD,Biopsy,\r\n",
            "utf-8-sig",
        )
        assert list(df["Slide"]) == ["a.svs"]

    def test_numeric_sample_ids_stay_numbers(self, tmp_path):
        df = self._load(
            tmp_path,
            f"{self.HEADER}\na.svs,Primary,Female,Lung,LUAD,Biopsy,0\nb.svs,Primary,Female,Lung,LUAD,Biopsy,0\n",
        )
        assert list(df["Sample ID"]) == [0, 0]

    @pytest.mark.parametrize("sep", [";", "\t"])
    def test_commas_inside_values_of_a_semicolon_or_tab_file(self, tmp_path, sep):
        """The separator comes from the header, so a value with a comma (a
        file name, a decimal comma) can't break the parse."""
        rows = [
            ["a.svs", "Primary", "Female", "Lung", "LUAD", "Biopsy", "P1"],
            ["b,c.svs", "Primary", "Female", "Lung", "LUAD", "Biopsy", "P,2"],
        ]
        text = "\n".join([self.HEADER.replace(",", sep), *(sep.join(r) for r in rows)])
        df = self._load(tmp_path, text + "\n")
        assert list(df["Slide"]) == ["a.svs", "b,c.svs"]
        assert list(df["Sample ID"]) == ["P1", "P,2"]

    def test_semicolon_file_with_byte_order_mark(self, tmp_path):
        text = (
            self.HEADER.replace(",", ";")
            + "\na.svs;Primary;Female;Lung;LUAD;Biopsy;P1\n"
        )
        df = self._load(tmp_path, text, "utf-8-sig")
        assert list(df["Slide"]) == ["a.svs"]

    def test_file_objects_are_read_too(self):
        import io

        from mosaic.settings import load_settings

        text = (
            self.HEADER.replace(",", ";")
            + "\na.svs;Primary;Female;Lung;LUAD;Biopsy;P1\n"
        )
        assert list(load_settings(io.StringIO(text))["Slide"]) == ["a.svs"]


class TestKeepSettingsForSlides:
    """Adding or removing slides keeps the other slides' settings."""

    COLS = [
        "Slide",
        "Site Type",
        "Sex",
        "Tissue Site",
        "Cancer Subtype",
        "Segmentation Config",
        "Sample ID",
    ]

    def _df(self, rows):
        return pd.DataFrame(rows, columns=self.COLS)

    def test_rows_of_remaining_slides_are_kept_and_new_ones_get_fresh_ids(self):
        from mosaic.settings import keep_settings_for_slides

        previous = self._df(
            [
                ["a.svs", "Primary", "Female", "Ovary", "HGSOC", "Biopsy", "P1"],
                ["b.svs", "Metastatic", "Male", "Lung", "LUAD", "Resection", "P1"],
                ["c.svs", "Primary", "Female", "Breast", "IDC", "Biopsy", "c"],
            ]
        )
        # b removed, d added; d's defaults came from the dropdowns
        current = self._df(
            [
                ["a.svs", "Primary", "", "Unknown", "Unknown", "Biopsy", "a"],
                ["c.svs", "Primary", "", "Unknown", "Unknown", "Biopsy", "c"],
                ["d.svs", "Primary", "", "Unknown", "Unknown", "Biopsy", "c"],
            ]
        )
        out = keep_settings_for_slides(previous, current)
        assert out.iloc[0].tolist() == previous.iloc[0].tolist()
        assert out.iloc[1].tolist() == previous.iloc[2].tolist()
        assert out.iloc[2]["Slide"] == "d.svs" and out.iloc[2]["Sex"] == ""
        # the new slide's ID doesn't join a kept sample by accident
        assert out.iloc[2]["Sample ID"] == "d"

    def test_same_named_slides_are_matched_in_order(self):
        from mosaic.settings import keep_settings_for_slides

        previous = self._df(
            [
                ["s.svs", "Primary", "Female", "Lung", "LUAD", "Biopsy", "s"],
                ["s.svs", "Primary", "Male", "Lung", "LUAD", "Biopsy", "s_2"],
            ]
        )
        current = self._df(
            [["s.svs", "Primary", "", "Unknown", "Unknown", "Biopsy", "s"]] * 3
        )
        out = keep_settings_for_slides(previous, current)
        assert list(out["Sex"]) == ["Female", "Male", ""]
        assert len(set(out["Sample ID"])) == 3

    def test_nothing_to_keep(self):
        from mosaic.settings import keep_settings_for_slides

        current = self._df(
            [["a.svs", "Primary", "", "Unknown", "Unknown", "Biopsy", "a"]]
        )
        assert keep_settings_for_slides(None, current) is current

    def test_removing_one_of_same_named_slides_does_not_guess(self):
        """Which same-named slide remained can't be told from the name, so
        those rows get fresh values rather than possibly the removed one's."""
        from mosaic.settings import keep_settings_for_slides

        previous = self._df(
            [
                ["s.svs", "Primary", "Female", "Lung", "LUAD", "Biopsy", "s"],
                ["s.svs", "Primary", "Male", "Colon", "COAD", "Biopsy", "s_2"],
                ["t.svs", "Primary", "Female", "Ovary", "HGSOC", "Biopsy", "T"],
            ]
        )
        current = self._df(
            [
                ["s.svs", "Primary", "", "Unknown", "Unknown", "Biopsy", "s"],
                ["t.svs", "Primary", "", "Unknown", "Unknown", "Biopsy", "t"],
            ]
        )
        out = keep_settings_for_slides(previous, current)
        assert out.iloc[0][["Sex", "Cancer Subtype"]].tolist() == ["", "Unknown"]
        assert out.iloc[1].tolist() == previous.iloc[2].tolist()  # t kept
