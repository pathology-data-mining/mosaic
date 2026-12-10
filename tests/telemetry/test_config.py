"""Tests for TelemetryConfig."""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from mosaic.telemetry.config import (
    TelemetryConfig,
    _detect_hf_spaces,
    _get_telemetry_directory,
)


class TestHFSpacesDetection:
    """Tests for HuggingFace Spaces detection."""

    def test_detect_hf_spaces_with_space_id(self):
        """Test detection when SPACE_ID is set."""
        with patch.dict(os.environ, {"SPACE_ID": "test-space"}):
            assert _detect_hf_spaces() is True

    def test_detect_hf_spaces_without_space_id(self):
        """Test detection when SPACE_ID is not set."""
        with patch.dict(os.environ, {}, clear=True):
            assert _detect_hf_spaces() is False


class TestTelemetryDirectory:
    """Tests for telemetry directory resolution."""

    def test_env_override(self):
        """Test MOSAIC_TELEMETRY_DIR environment override."""
        with patch.dict(os.environ, {"MOSAIC_TELEMETRY_DIR": "/custom/path"}):
            result = _get_telemetry_directory()
            assert result == Path("/custom/path")

    def test_fallback_to_temp(self):
        """Test fallback to temp directory."""
        with patch.dict(os.environ, {}, clear=True):
            result = _get_telemetry_directory()
            assert "mosaic_telemetry" in str(result)
            assert tempfile.gettempdir() in str(result)


class TestTelemetryConfig:
    """Tests for TelemetryConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        with patch.dict(os.environ, {}, clear=True):
            config = TelemetryConfig()
            assert config.enabled is True
            assert config.hf_repo is None
            assert config.idle_timeout_min == 30
            assert config.heartbeat_interval_sec == 300

    def test_enabled_from_env(self):
        """Test enabling/disabling via environment."""
        with patch.dict(os.environ, {"MOSAIC_TELEMETRY_ENABLED": "false"}):
            config = TelemetryConfig()
            assert config.enabled is False

        with patch.dict(os.environ, {"MOSAIC_TELEMETRY_ENABLED": "true"}):
            config = TelemetryConfig()
            assert config.enabled is True

    def test_hourly_rate_from_env(self):
        """Test hourly rate from environment."""
        with patch.dict(os.environ, {"MOSAIC_HOURLY_RATE": "1.50"}):
            config = TelemetryConfig()
            assert config.hourly_rate == 1.50

    def test_hourly_rate_default_hf_spaces(self):
        """Test default hourly rate on HF Spaces (t4-small memory)."""
        with (
            patch.dict(os.environ, {"SPACE_ID": "test-space"}, clear=True),
            patch("mosaic.telemetry.config._container_memory_gb", return_value=15.0),
        ):
            config = TelemetryConfig()
            assert config.hourly_rate == 0.40
            assert config.is_hf_spaces is True

    def test_hourly_rate_default_non_hf(self):
        """Test default hourly rate outside HF Spaces."""
        with patch.dict(os.environ, {}, clear=True):
            config = TelemetryConfig()
            assert config.hourly_rate == 0.0
            assert config.is_hf_spaces is False

    def test_hf_repo_from_env(self):
        """Test HF repo from environment."""
        with patch.dict(os.environ, {"MOSAIC_TELEMETRY_HF_REPO": "org/repo"}):
            config = TelemetryConfig()
            assert config.hf_repo == "org/repo"

    def test_idle_timeout_from_env(self):
        """Test idle timeout from environment."""
        with patch.dict(os.environ, {"MOSAIC_IDLE_TIMEOUT_MIN": "60"}):
            config = TelemetryConfig()
            assert config.idle_timeout_min == 60

    def test_custom_base_dir(self):
        """Test custom base directory."""
        custom_path = Path("/custom/telemetry")
        config = TelemetryConfig(base_dir=custom_path)
        assert config.base_dir == custom_path

    def test_base_dir_string_conversion(self):
        """Test that string base_dir is converted to Path."""
        config = TelemetryConfig(base_dir="/custom/path")
        assert isinstance(config.base_dir, Path)
        assert config.base_dir == Path("/custom/path")


class TestHourlyRateByHardware:
    """On HF Spaces the default rate follows the T4 tier (by memory limit)."""

    def _rate(self, monkeypatch, on_spaces, memory_gb, env=None):
        from mosaic.telemetry import config

        monkeypatch.delenv("MOSAIC_HOURLY_RATE", raising=False)
        if env is not None:
            monkeypatch.setenv("MOSAIC_HOURLY_RATE", env)
        monkeypatch.setattr(config, "_detect_hf_spaces", lambda: on_spaces)
        monkeypatch.setattr(config, "_container_memory_gb", lambda: memory_gb)
        return config._get_default_hourly_rate()

    def test_t4_medium(self, monkeypatch):
        assert self._rate(monkeypatch, True, 30.0) == 0.60

    def test_t4_small(self, monkeypatch):
        assert self._rate(monkeypatch, True, 15.0) == 0.40

    def test_unknown_memory_falls_back_to_t4_small(self, monkeypatch):
        assert self._rate(monkeypatch, True, None) == 0.40

    def test_env_override_and_off_spaces(self, monkeypatch):
        assert self._rate(monkeypatch, True, 30.0, env="1.05") == 1.05
        assert self._rate(monkeypatch, False, 30.0) == 0.0
