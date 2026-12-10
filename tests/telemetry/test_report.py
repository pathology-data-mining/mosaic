"""Tests for telemetry report generation."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

# Import functions to test - using absolute imports
import sys
from pathlib import Path as PathLib

# Add scripts directory to path to import telemetry_report
scripts_dir = PathLib(__file__).parent.parent.parent / "scripts"
sys.path.insert(0, str(scripts_dir))

from telemetry_report import (
    load_events,
    is_report_empty,
    generate_text_report,
    generate_html_report,
    send_email,
)


class TestLoadEvents:
    """Tests for load_events function."""

    def test_load_events_no_directory(self, tmp_path):
        """Test loading events when directory doesn't exist."""
        telemetry_dir = tmp_path / "nonexistent"
        events = load_events(telemetry_dir, "session")
        assert events == []

    def test_load_events_empty_directory(self, tmp_path):
        """Test loading events from empty directory."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()
        events = load_events(tmp_path, "session")
        assert events == []

    def test_load_events_all_files(self, tmp_path):
        """Test loading all events without date filter."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        # Create test files
        events_day1 = [
            {"event_type": "session", "timestamp": "2026-01-20T10:00:00Z"},
            {"event_type": "session", "timestamp": "2026-01-20T11:00:00Z"},
        ]
        events_day2 = [
            {"event_type": "session", "timestamp": "2026-01-21T10:00:00Z"},
        ]

        file1 = daily_dir / "session_2026-01-20.jsonl"
        file2 = daily_dir / "session_2026-01-21.jsonl"

        with open(file1, "w", encoding="utf-8") as f:
            for event in events_day1:
                f.write(json.dumps(event) + "\n")

        with open(file2, "w", encoding="utf-8") as f:
            for event in events_day2:
                f.write(json.dumps(event) + "\n")

        # Load all events
        events = load_events(tmp_path, "session")
        assert len(events) == 3

    def test_load_events_specific_date(self, tmp_path):
        """Test loading events for specific date."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        # Create test files
        file1 = daily_dir / "usage_2026-01-20.jsonl"
        file2 = daily_dir / "usage_2026-01-21.jsonl"

        with open(file1, "w", encoding="utf-8") as f:
            f.write(json.dumps({"event_type": "usage", "slide_count": 1}) + "\n")

        with open(file2, "w", encoding="utf-8") as f:
            f.write(json.dumps({"event_type": "usage", "slide_count": 2}) + "\n")

        # Load events for specific date
        events = load_events(tmp_path, "usage", date="2026-01-20")
        assert len(events) == 1
        assert events[0]["slide_count"] == 1

    def test_load_events_empty_lines(self, tmp_path):
        """Test loading events with empty lines in file."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        file_path = daily_dir / "failure_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"error_type": "Error1"}) + "\n")
            f.write("\n")  # Empty line
            f.write(json.dumps({"error_type": "Error2"}) + "\n")
            f.write("  \n")  # Whitespace line

        events = load_events(tmp_path, "failure", date="2026-01-20")
        assert len(events) == 2


class TestIsReportEmpty:
    """Tests for is_report_empty function."""

    def test_all_empty(self):
        """Test with all empty lists."""
        assert is_report_empty([], [], [], []) is True

    def test_has_sessions(self):
        """Test with sessions data."""
        sessions = [{"event_type": "app_start"}]
        assert is_report_empty(sessions, [], [], []) is False

    def test_has_usage(self):
        """Test with usage data."""
        usage = [{"event_type": "analysis_start"}]
        assert is_report_empty([], usage, [], []) is False

    def test_has_resources(self):
        """Test with resource data."""
        resources = [{"tile_count": 1000}]
        assert is_report_empty([], [], resources, []) is False

    def test_has_failures(self):
        """Test with failure data."""
        failures = [{"error_type": "ValueError"}]
        assert is_report_empty([], [], [], failures) is False

    def test_multiple_data_types(self):
        """Test with multiple data types."""
        sessions = [{"event_type": "app_start"}]
        failures = [{"error_type": "ValueError"}]
        assert is_report_empty(sessions, [], [], failures) is False


class TestGenerateTextReport:
    """Tests for generate_text_report function."""

    def test_empty_report(self, tmp_path):
        """Test generating report with no data."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        report = generate_text_report(tmp_path)
        assert "MOSAIC TELEMETRY REPORT" in report
        assert "NO FAILURES" in report
        assert "===" in report

    def test_report_with_sessions(self, tmp_path):
        """Test report with session data."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        sessions = [
            {
                "event_type": "app_shutdown",
                "uptime_sec": 3600,
                "analysis_time_sec": 1800,
                "analysis_count": 5,
                "hourly_rate": 0.40,
            }
        ]

        file_path = daily_dir / "session_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for session in sessions:
                f.write(json.dumps(session) + "\n")

        report = generate_text_report(tmp_path)
        assert "COST SUMMARY" in report
        assert "Total uptime: 1.00 hours" in report
        assert "Estimated cost: $0.40" in report
        assert "App sessions: 1" in report

    def test_report_with_heartbeats(self, tmp_path):
        """Test report with running sessions (heartbeats)."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        heartbeats = [
            {
                "event_type": "heartbeat",
                "app_start_time": "2026-01-20T10:00:00Z",
                "uptime_sec": 7200,
                "analysis_time_sec": 3600,
                "analysis_count": 3,
                "hourly_rate": 0.40,
            }
        ]

        file_path = daily_dir / "session_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for hb in heartbeats:
                f.write(json.dumps(hb) + "\n")

        report = generate_text_report(tmp_path)
        assert "COST SUMMARY" in report
        assert "Running sessions: 1" in report

    def test_report_with_usage(self, tmp_path):
        """Test report with usage data."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        usage = [
            {
                "event_type": "analysis_start",
                "slide_count": 3,
                "session_hash": "session1",
                "site_type": "Primary",
                "seg_config": "Resection",
            },
            {
                "event_type": "analysis_complete",
                "success": True,
                "duration_sec": 300,
            },
        ]

        file_path = daily_dir / "usage_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for event in usage:
                f.write(json.dumps(event) + "\n")

        report = generate_text_report(tmp_path)
        assert "USAGE SUMMARY" in report
        assert "Analyses started: 1" in report
        assert "Analyses completed: 1" in report
        assert "Total slides processed: 3" in report
        assert "Primary: 1" in report
        assert "Resection: 1" in report

    def test_report_with_failures(self, tmp_path):
        """Test report with failure data."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        failures = [
            {
                "error_type": "ValueError",
                "error_message": "Invalid input parameter",
                "error_stage": "preprocessing",
            },
            {
                "error_type": "RuntimeError",
                "error_message": "GPU out of memory",
                "error_stage": "inference",
            },
            {
                "error_type": "ValueError",
                "error_message": "Another ValueError",
                "error_stage": "postprocessing",
            },
        ]

        file_path = daily_dir / "failure_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for failure in failures:
                f.write(json.dumps(failure) + "\n")

        report = generate_text_report(tmp_path)
        assert "FAILURES (3)" in report
        assert "ValueError: 2" in report
        assert "RuntimeError: 1" in report
        assert "Recent failure messages:" in report

    def test_report_with_date_filter(self, tmp_path):
        """Test report with specific date filter."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        # Create files for two dates
        for date in ["2026-01-20", "2026-01-21"]:
            file_path = daily_dir / f"usage_{date}.jsonl"
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(
                    json.dumps({"event_type": "analysis_start", "slide_count": 1})
                    + "\n"
                )

        report = generate_text_report(tmp_path, date="2026-01-20")
        assert "for 2026-01-20" in report

    def test_report_with_cached_analysis(self, tmp_path):
        """Test report shows cached slide count and cache hit rate."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        usage = [
            # Batch 1: Fully cached (1/1 slides cached)
            {
                "event_type": "analysis_start",
                "slide_count": 1,
                "session_hash": "s1",
                "site_type": "Primary",
                "seg_config": "TCGA",
            },
            {
                "event_type": "analysis_complete",
                "success": True,
                "duration_sec": 2.0,
                "slide_count": 1,
                "cached_slide_count": 1,  # Fully cached
            },
            # Batch 2: Fresh (0/1 slides cached)
            {
                "event_type": "analysis_start",
                "slide_count": 1,
                "session_hash": "s2",
                "site_type": "Primary",
                "seg_config": "TCGA",
            },
            {
                "event_type": "analysis_complete",
                "success": True,
                "duration_sec": 120.0,
                "slide_count": 1,
                # No cached_slide_count = 0 cached
            },
        ]

        file_path = daily_dir / "usage_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for event in usage:
                f.write(json.dumps(event) + "\n")

        report = generate_text_report(tmp_path)
        # Should show 1 cached slide out of 2 total
        assert "Cached slides: 1" in report
        assert "Cache hit rate: 50.0%" in report
        # Average duration should exclude fully cached batch (2s),
        # only include the fresh one (120s)
        assert "Average analysis duration: 120.0s" in report

    def test_report_without_cached_analysis(self, tmp_path):
        """Test report omits cache stats when no cache hits."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        usage = [
            {
                "event_type": "analysis_start",
                "slide_count": 1,
                "session_hash": "s1",
                "site_type": "Primary",
                "seg_config": "Biopsy",
            },
            {
                "event_type": "analysis_complete",
                "success": True,
                "duration_sec": 60.0,
                "slide_count": 1,
            },
        ]

        file_path = daily_dir / "usage_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for event in usage:
                f.write(json.dumps(event) + "\n")

        report = generate_text_report(tmp_path)
        assert "Cached slides" not in report
        assert "Cache hit rate" not in report

    def test_report_with_resources(self, tmp_path):
        """Test report with resource data."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        resources = [
            {
                "total_duration_sec": 7200,
                "tile_count": 50000,
                "peak_gpu_memory_gb": 12.5,
            }
        ]

        file_path = daily_dir / "resource_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for resource in resources:
                f.write(json.dumps(resource) + "\n")

        report = generate_text_report(tmp_path)
        assert "RESOURCE SUMMARY" in report
        assert "Total slide processing time: 2.00 hours" in report
        assert "Total tiles processed: 50,000" in report
        assert "Peak GPU memory: 12.50 GB" in report


class TestGenerateHtmlReport:
    """Tests for generate_html_report function."""

    def test_html_structure(self, tmp_path):
        """Test basic HTML structure."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        report = generate_html_report(tmp_path)
        assert "<!DOCTYPE html>" in report
        assert "<html>" in report
        assert "</html>" in report
        assert "Mosaic Telemetry Report" in report

    def test_html_with_data(self, tmp_path):
        """Test HTML report with data."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        usage = [
            {"event_type": "analysis_start", "slide_count": 2, "session_hash": "s1"},
            {"event_type": "analysis_complete", "success": True},
        ]

        file_path = daily_dir / "usage_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for event in usage:
                f.write(json.dumps(event) + "\n")

        report = generate_html_report(tmp_path)
        assert "<h2>Usage Summary</h2>" in report
        assert "<table>" in report
        assert "Analyses started" in report
        assert "<td>1</td>" in report  # 1 analysis started

    def test_html_with_cached_analysis(self, tmp_path):
        """Test HTML report shows cached slide count and hit rate."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        usage = [
            {
                "event_type": "analysis_start",
                "slide_count": 1,
                "session_hash": "s1",
            },
            {
                "event_type": "analysis_complete",
                "success": True,
                "duration_sec": 2.0,
                "slide_count": 1,
                "cached_slide_count": 1,
            },
        ]

        file_path = daily_dir / "usage_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for event in usage:
                f.write(json.dumps(event) + "\n")

        report = generate_html_report(tmp_path)
        assert "Cached slides" in report
        assert "Cache hit rate" in report

    def test_html_with_failures(self, tmp_path):
        """Test HTML report with failures."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        failures = [
            {"error_type": "ValueError", "error_message": "Test error"},
        ]

        file_path = daily_dir / "failure_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for failure in failures:
                f.write(json.dumps(failure) + "\n")

        report = generate_html_report(tmp_path)
        assert "<h2>Failures (1)</h2>" in report
        assert "ValueError" in report


class TestSendEmail:
    """Tests for send_email function."""

    @patch("telemetry_report.smtplib.SMTP")
    def test_send_text_email(self, mock_smtp):
        """Test sending text email."""
        mock_server = MagicMock()
        mock_smtp.return_value.__enter__.return_value = mock_server

        report = "Test report content"
        send_email(report, "test@example.com", "Test Subject", format="text")

        mock_smtp.assert_called_once()
        mock_server.sendmail.assert_called_once()

    @patch("telemetry_report.smtplib.SMTP")
    def test_send_html_email(self, mock_smtp):
        """Test sending HTML email."""
        mock_server = MagicMock()
        mock_smtp.return_value.__enter__.return_value = mock_server

        report = "<html><body>Test</body></html>"
        send_email(report, "test@example.com", "Test Subject", format="html")

        mock_smtp.assert_called_once()
        mock_server.sendmail.assert_called_once()

    @patch("telemetry_report.smtplib.SMTP")
    @patch.dict(
        "os.environ",
        {"SMTP_USER": "user", "SMTP_PASS": "pass"},
    )
    def test_send_email_with_auth(self, mock_smtp):
        """Test sending email with SMTP authentication."""
        mock_server = MagicMock()
        mock_smtp.return_value.__enter__.return_value = mock_server

        report = "Test report"
        send_email(report, "test@example.com", "Test Subject")

        mock_server.starttls.assert_called_once()
        mock_server.login.assert_called_once_with("user", "pass")

    @patch("telemetry_report.smtplib.SMTP")
    @patch.dict(
        "os.environ",
        {
            "SMTP_HOST": "mail.example.com",
            "SMTP_PORT": "587",
            "SMTP_FROM": "noreply@example.com",
        },
    )
    def test_send_email_custom_config(self, mock_smtp, capsys):
        """Test sending email with custom SMTP configuration."""
        mock_server = MagicMock()
        mock_smtp.return_value.__enter__.return_value = mock_server

        report = "Test report"
        send_email(report, "test@example.com", "Test Subject")

        mock_smtp.assert_called_once_with("mail.example.com", 587)
        sender = mock_server.sendmail.call_args[0][0]
        assert sender == "noreply@example.com"
        assert "SMTP_FROM" not in capsys.readouterr().err

    @patch("telemetry_report.smtplib.SMTP")
    def test_send_email_warns_without_smtp_from(self, mock_smtp, monkeypatch, capsys):
        """The placeholder sender is often dropped by list servers; warn about it."""
        monkeypatch.delenv("SMTP_FROM", raising=False)
        mock_server = MagicMock()
        mock_smtp.return_value.__enter__.return_value = mock_server

        send_email("Test report", "test@example.com", "Test Subject")

        mock_server.sendmail.assert_called_once()
        assert "SMTP_FROM" in capsys.readouterr().err


class TestIntegration:
    """Integration tests for complete report generation workflow."""

    def test_full_workflow_with_all_data(self, tmp_path):
        """Test complete workflow with all event types."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        # Create comprehensive test data
        sessions = [
            {
                "event_type": "app_shutdown",
                "uptime_sec": 3600,
                "analysis_time_sec": 1800,
                "analysis_count": 5,
                "hourly_rate": 0.40,
            }
        ]
        usage = [
            {
                "event_type": "analysis_start",
                "slide_count": 10,
                "session_hash": "test123",
                "site_type": "Primary",
                "seg_config": "Resection",
            },
            {
                "event_type": "analysis_complete",
                "success": True,
                "duration_sec": 600,
            },
        ]
        resources = [
            {
                "total_duration_sec": 1800,
                "tile_count": 25000,
                "peak_gpu_memory_gb": 8.5,
            }
        ]
        failures = [
            {
                "error_type": "ValueError",
                "error_message": "Invalid parameter",
                "error_stage": "preprocessing",
            }
        ]

        # Write all data
        for event_type, data in [
            ("session", sessions),
            ("usage", usage),
            ("resource", resources),
            ("failure", failures),
        ]:
            file_path = daily_dir / f"{event_type}_2026-01-20.jsonl"
            with open(file_path, "w", encoding="utf-8") as f:
                for event in data:
                    f.write(json.dumps(event) + "\n")

        # Test text report
        text_report = generate_text_report(tmp_path)
        assert "COST SUMMARY" in text_report
        assert "USAGE SUMMARY" in text_report
        assert "RESOURCE SUMMARY" in text_report
        assert "FAILURES (1)" in text_report

        # Test HTML report
        html_report = generate_html_report(tmp_path)
        assert "<h2>Cost Summary</h2>" in html_report
        assert "<h2>Usage Summary</h2>" in html_report
        assert "<h2>Failures (1)</h2>" in html_report

        # Verify not empty
        loaded_sessions = load_events(tmp_path, "session", "2026-01-20")
        loaded_usage = load_events(tmp_path, "usage", "2026-01-20")
        loaded_resources = load_events(tmp_path, "resource", "2026-01-20")
        loaded_failures = load_events(tmp_path, "failure", "2026-01-20")

        assert not is_report_empty(
            loaded_sessions, loaded_usage, loaded_resources, loaded_failures
        )

    def test_skip_empty_workflow(self, tmp_path):
        """Test workflow for skip-empty feature."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        # Create empty directory structure
        sessions = load_events(tmp_path, "session")
        usage = load_events(tmp_path, "usage")
        resources = load_events(tmp_path, "resource")
        failures = load_events(tmp_path, "failure")

        # Should be empty
        assert is_report_empty(sessions, usage, resources, failures) is True

        # Add one event
        file_path = daily_dir / "usage_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(
                json.dumps({"event_type": "analysis_start", "slide_count": 1}) + "\n"
            )

        # Should no longer be empty
        usage = load_events(tmp_path, "usage")
        assert is_report_empty([], usage, [], []) is False


class TestCLI:
    """Tests for command-line interface."""

    def test_main_with_skip_empty_no_data(self, tmp_path, capsys):
        """Test main function with --skip-empty and no data."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        # Mock sys.argv
        with patch("sys.argv", ["telemetry_report.py", str(tmp_path), "--skip-empty"]):
            with pytest.raises(SystemExit) as exc_info:
                from telemetry_report import main

                main()

            # Should exit with code 0 (success, but skipped)
            assert exc_info.value.code == 0

        # Check output
        captured = capsys.readouterr()
        assert "Skipping empty report" in captured.out

    def test_main_with_skip_empty_with_data(self, tmp_path, capsys):
        """Test main function with --skip-empty and data present."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        # Add some data
        file_path = daily_dir / "usage_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(
                json.dumps({"event_type": "analysis_start", "slide_count": 1}) + "\n"
            )

        # Mock sys.argv
        with patch("sys.argv", ["telemetry_report.py", str(tmp_path), "--skip-empty"]):
            from telemetry_report import main

            main()

        # Check that report was generated
        captured = capsys.readouterr()
        assert "MOSAIC TELEMETRY REPORT" in captured.out
        assert "USAGE SUMMARY" in captured.out

    def test_main_without_skip_empty(self, tmp_path, capsys):
        """Test main function without --skip-empty generates report even if empty."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        # Mock sys.argv
        with patch("sys.argv", ["telemetry_report.py", str(tmp_path)]):
            from telemetry_report import main

            main()

        # Check that report was generated even though it's empty
        captured = capsys.readouterr()
        assert "MOSAIC TELEMETRY REPORT" in captured.out
        assert "NO FAILURES" in captured.out

    def test_main_with_date_filter(self, tmp_path, capsys):
        """Test main function with date filter."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        # Create data for specific date
        file_path = daily_dir / "usage_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(
                json.dumps({"event_type": "analysis_start", "slide_count": 5}) + "\n"
            )

        # Mock sys.argv
        with patch(
            "sys.argv", ["telemetry_report.py", str(tmp_path), "--date", "2026-01-20"]
        ):
            from telemetry_report import main

            main()

        captured = capsys.readouterr()
        assert "for 2026-01-20" in captured.out

    @patch("telemetry_report.send_email")
    def test_main_with_email(self, mock_send_email, tmp_path, capsys):
        """Test main function with email option."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        # Add some data
        file_path = daily_dir / "usage_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(
                json.dumps({"event_type": "analysis_start", "slide_count": 1}) + "\n"
            )

        # Mock sys.argv
        with patch(
            "sys.argv",
            [
                "telemetry_report.py",
                str(tmp_path),
                "--email",
                "test@example.com",
            ],
        ):
            from telemetry_report import main

            main()

        # Verify email was sent
        mock_send_email.assert_called_once()
        captured = capsys.readouterr()
        assert "Report sent to test@example.com" in captured.out

    @patch("telemetry_report.send_email")
    def test_main_with_skip_empty_and_email(self, mock_send_email, tmp_path, capsys):
        """Test that email is not sent when report is empty with --skip-empty."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        # Mock sys.argv
        with patch(
            "sys.argv",
            [
                "telemetry_report.py",
                str(tmp_path),
                "--email",
                "test@example.com",
                "--skip-empty",
            ],
        ):
            with pytest.raises(SystemExit) as exc_info:
                from telemetry_report import main

                main()

            assert exc_info.value.code == 0

        # Verify email was NOT sent
        mock_send_email.assert_not_called()
        captured = capsys.readouterr()
        assert "Skipping empty report" in captured.out

    def test_main_html_format(self, tmp_path, capsys):
        """Test main function with HTML format."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        # Add some data
        file_path = daily_dir / "usage_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(
                json.dumps({"event_type": "analysis_start", "slide_count": 1}) + "\n"
            )

        # Mock sys.argv
        with patch(
            "sys.argv",
            ["telemetry_report.py", str(tmp_path), "--format", "html"],
        ):
            from telemetry_report import main

            main()

        captured = capsys.readouterr()
        assert "<!DOCTYPE html>" in captured.out
        assert "<html>" in captured.out


class TestLongFormat:
    """Tests for long format detailed reporting."""

    def test_long_format_text_with_sessions(self, tmp_path):
        """Test long format shows detailed session breakdown."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        sessions = [
            {
                "event_type": "app_shutdown",
                "timestamp": "2026-01-20T10:00:00Z",
                "app_start_time": "2026-01-20T08:00:00Z",
                "uptime_sec": 7200,
                "analysis_time_sec": 3600,
                "analysis_count": 5,
                "hourly_rate": 0.40,
            },
            {
                "event_type": "heartbeat",
                "timestamp": "2026-01-20T14:00:00Z",
                "app_start_time": "2026-01-20T12:00:00Z",
                "uptime_sec": 7200,
                "analysis_time_sec": 1800,
                "analysis_count": 3,
                "hourly_rate": 0.40,
            },
        ]

        file_path = daily_dir / "session_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for session in sessions:
                f.write(json.dumps(session) + "\n")

        report = generate_text_report(tmp_path, long=True)

        # Check for detailed session breakdown section
        assert "DETAILED SESSION BREAKDOWN" in report
        assert "Session 1 [Completed]:" in report
        assert "Session 2 [Running]:" in report
        assert "Start time: 2026-01-20T08:00:00Z" in report
        assert "Start time: 2026-01-20T12:00:00Z" in report
        assert "Uptime: 2.00 hrs" in report
        assert "Active analysis: 1.00 hrs (50.0%)" in report
        assert "Active analysis: 0.50 hrs (25.0%)" in report
        assert "Analyses completed: 5" in report
        assert "Analyses completed: 3" in report
        assert "Cost: $0.80" in report
        assert "Cost per analysis:" in report

    def test_long_format_text_with_analyses(self, tmp_path):
        """Test long format shows detailed analysis breakdown."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        usage = [
            {
                "event_type": "analysis_start",
                "timestamp": "2026-01-20T10:00:00Z",
                "session_hash": "abc123def456",
                "slide_count": 3,
                "site_type": "Primary",
                "seg_config": "Resection",
                "hf_username": "user1",
            },
            {
                "event_type": "analysis_complete",
                "timestamp": "2026-01-20T10:05:00Z",
                "success": True,
                "duration_sec": 300,
                "slide_count": 3,
                "cached_slide_count": 1,
            },
            {
                "event_type": "analysis_start",
                "timestamp": "2026-01-20T11:00:00Z",
                "session_hash": "xyz789ghi012",
                "slide_count": 2,
                "site_type": "Metastatic",
                "seg_config": "TCGA",
                "hf_username": "user2",
            },
            {
                "event_type": "analysis_complete",
                "timestamp": "2026-01-20T11:03:00Z",
                "success": False,
                "duration_sec": 180,
                "slide_count": 2,
            },
        ]

        file_path = daily_dir / "usage_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for event in usage:
                f.write(json.dumps(event) + "\n")

        report = generate_text_report(tmp_path, long=True)

        # Check for detailed analysis breakdown section
        assert "DETAILED ANALYSIS BREAKDOWN" in report
        assert "Analysis 1:" in report
        assert "Analysis 2:" in report
        assert "Timestamp: 2026-01-20T10:00:00Z" in report
        assert "Timestamp: 2026-01-20T11:00:00Z" in report
        assert "User: user1" in report
        assert "User: user2" in report
        assert "Session: abc123def456..." in report
        assert "Session: xyz789ghi012..." in report
        assert "Slides: 3" in report
        assert "Slides: 2" in report
        assert "Site type: Primary" in report
        assert "Site type: Metastatic" in report
        assert "Segmentation: Resection" in report
        assert "Segmentation: TCGA" in report
        assert "Status: Success" in report
        assert "Status: Failed" in report
        assert "Duration: 300.0s" in report
        assert "Duration: 180.0s" in report
        assert "Cached slides: 1/3" in report

    def test_long_format_text_with_failures(self, tmp_path):
        """Test long format shows detailed failure breakdown."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        failures = [
            {
                "timestamp": "2026-01-20T10:00:00Z",
                "error_type": "ValueError",
                "error_message": "Invalid input parameter xyz",
                "error_stage": "preprocessing",
                "session_hash": "session123",
                "hf_username": "user1",
                "slide_path": "/data/slides/slide1.svs",
                "stack_trace": "Traceback (most recent call last):\n  File test.py line 10\n    raise ValueError",
            },
            {
                "timestamp": "2026-01-20T11:00:00Z",
                "error_type": "RuntimeError",
                "error_message": "GPU out of memory",
                "error_stage": "inference",
                "session_hash": "session456",
                "hf_username": "user2",
                "slide_path": "/data/slides/slide2.svs",
            },
        ]

        file_path = daily_dir / "failure_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for failure in failures:
                f.write(json.dumps(failure) + "\n")

        report = generate_text_report(tmp_path, long=True)

        # Check for detailed failure breakdown section (newest first)
        assert "DETAILED FAILURE BREAKDOWN" in report
        assert "Failure 1:" in report
        assert "Failure 2:" in report
        assert "Timestamp: 2026-01-20T11:00:00Z" in report  # Newer one first
        assert "Timestamp: 2026-01-20T10:00:00Z" in report
        assert "User: user1" in report
        assert "User: user2" in report
        assert "Session: session123..." in report
        assert "Session: session456..." in report
        assert "Error type: ValueError" in report
        assert "Error type: RuntimeError" in report
        assert "Stage: preprocessing" in report
        assert "Stage: inference" in report
        assert "Slide: /data/slides/slide1.svs" in report
        assert "Slide: /data/slides/slide2.svs" in report
        assert "Message: Invalid input parameter xyz" in report
        assert "Message: GPU out of memory" in report
        assert "Stack trace:" in report
        assert "Traceback (most recent call last):" in report

    def test_long_format_html_with_sessions(self, tmp_path):
        """Test long format HTML shows detailed session table."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        sessions = [
            {
                "event_type": "app_shutdown",
                "timestamp": "2026-01-20T10:00:00Z",
                "app_start_time": "2026-01-20T08:00:00Z",
                "uptime_sec": 3600,
                "analysis_time_sec": 1800,
                "analysis_count": 5,
                "hourly_rate": 0.40,
            },
        ]

        file_path = daily_dir / "session_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for session in sessions:
                f.write(json.dumps(session) + "\n")

        report = generate_html_report(tmp_path, long=True)

        # Check for detailed session breakdown section
        assert "<h2>Detailed Session Breakdown</h2>" in report
        assert "<th>Status</th>" in report
        assert "<th>Start Time</th>" in report
        assert "<th>Uptime</th>" in report
        assert "<th>Utilization</th>" in report
        assert "<th>Cost</th>" in report
        assert "Completed" in report  # Status value
        assert "2026-01-20T08:00:00Z" in report
        assert "1.00h" in report
        assert "50.0%" in report
        assert "$0.40" in report

    def test_long_format_html_with_analyses(self, tmp_path):
        """Test long format HTML shows detailed analysis table."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        usage = [
            {
                "event_type": "analysis_start",
                "timestamp": "2026-01-20T10:00:00Z",
                "session_hash": "abc123def456",
                "slide_count": 3,
                "site_type": "Primary",
                "hf_username": "user1",
            },
            {
                "event_type": "analysis_complete",
                "timestamp": "2026-01-20T10:05:00Z",  # Added timestamp
                "success": True,
                "duration_sec": 300,
                "slide_count": 3,
                "cached_slide_count": 2,
            },
        ]

        file_path = daily_dir / "usage_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for event in usage:
                f.write(json.dumps(event) + "\n")

        report = generate_html_report(tmp_path, long=True)

        # Check for detailed analysis breakdown section
        assert "<h2>Detailed Analysis Breakdown</h2>" in report
        assert "<th>Timestamp</th>" in report
        assert "<th>User</th>" in report
        assert "<th>Session</th>" in report
        assert "<th>Status</th>" in report
        assert "<th>Duration</th>" in report
        assert "<th>Cached</th>" in report
        assert "2026-01-20T10:00:00Z" in report
        assert "user1" in report
        assert "abc123def456" in report
        assert "Success" in report
        assert "300.0s" in report
        assert "2/3" in report

    def test_long_format_html_with_failures(self, tmp_path):
        """Test long format HTML shows detailed failure table."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        failures = [
            {
                "timestamp": "2026-01-20T10:00:00Z",
                "error_type": "ValueError",
                "error_message": "Invalid input parameter",
                "error_stage": "preprocessing",
                "hf_username": "user1",
            },
        ]

        file_path = daily_dir / "failure_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for failure in failures:
                f.write(json.dumps(failure) + "\n")

        report = generate_html_report(tmp_path, long=True)

        # Check for detailed failure breakdown section
        assert "<h2>Detailed Failure Breakdown</h2>" in report
        assert "<th>Timestamp</th>" in report
        assert "<th>User</th>" in report
        assert "<th>Error Type</th>" in report
        assert "<th>Stage</th>" in report
        assert "<th>Message</th>" in report
        assert "2026-01-20T10:00:00Z" in report
        assert "user1" in report
        assert "ValueError" in report
        assert "preprocessing" in report
        assert "Invalid input parameter" in report

    def test_long_format_without_data(self, tmp_path):
        """Test long format with no data doesn't crash."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        report_text = generate_text_report(tmp_path, long=True)
        report_html = generate_html_report(tmp_path, long=True)

        # Should still generate valid reports
        assert "MOSAIC TELEMETRY REPORT" in report_text
        assert "NO FAILURES" in report_text
        assert "<html>" in report_html

        # Long format sections should not appear if no data
        assert "DETAILED SESSION BREAKDOWN" not in report_text
        assert "DETAILED ANALYSIS BREAKDOWN" not in report_text
        assert "<h2>Detailed Session Breakdown</h2>" not in report_html

    def test_short_format_default(self, tmp_path):
        """Test that default format is short (no long sections)."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        sessions = [
            {
                "event_type": "app_shutdown",
                "uptime_sec": 3600,
                "analysis_time_sec": 1800,
                "analysis_count": 5,
                "hourly_rate": 0.40,
            }
        ]

        file_path = daily_dir / "session_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for session in sessions:
                f.write(json.dumps(session) + "\n")

        report = generate_text_report(tmp_path, long=False)

        # Should have summary section but not detailed breakdown
        assert "COST SUMMARY" in report
        assert "DETAILED SESSION BREAKDOWN" not in report

    def test_long_format_with_none_username(self, tmp_path):
        """Test long format handles None hf_username (anonymous users)."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        # Analysis with None hf_username (anonymous/not logged in user)
        usage = [
            {
                "event_type": "analysis_start",
                "timestamp": "2026-01-20T10:00:00Z",
                "session_hash": "abc123def456",
                "slide_count": 2,
                "site_type": "Primary",
                "hf_username": None,  # None instead of a username
            },
            {
                "event_type": "analysis_complete",
                "timestamp": "2026-01-20T10:05:00Z",
                "success": True,
                "duration_sec": 250,
                "slide_count": 2,
            },
        ]

        file_path = daily_dir / "usage_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for event in usage:
                f.write(json.dumps(event) + "\n")

        # Test text report
        report_text = generate_text_report(tmp_path, long=True)
        assert "DETAILED ANALYSIS BREAKDOWN" in report_text
        assert "User: Anonymous" in report_text
        assert "User: None" not in report_text

        # Test HTML report
        report_html = generate_html_report(tmp_path, long=True)
        assert "<h2>Detailed Analysis Breakdown</h2>" in report_html
        assert "<td>Anonymous</td>" in report_html
        assert "<td>None</td>" not in report_html

    def test_cli_with_long_flag(self, tmp_path, capsys):
        """Test CLI with --long flag."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        # Add some data
        sessions = [
            {
                "event_type": "app_shutdown",
                "timestamp": "2026-01-20T10:00:00Z",
                "app_start_time": "2026-01-20T08:00:00Z",
                "uptime_sec": 3600,
                "analysis_time_sec": 1800,
                "analysis_count": 3,
                "hourly_rate": 0.40,
            }
        ]

        file_path = daily_dir / "session_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for session in sessions:
                f.write(json.dumps(session) + "\n")

        # Mock sys.argv
        with patch("sys.argv", ["telemetry_report.py", str(tmp_path), "--long"]):
            from telemetry_report import main

            main()

        captured = capsys.readouterr()
        assert "DETAILED SESSION BREAKDOWN" in captured.out
        assert "Session 1 [Completed]:" in captured.out

    def test_long_format_with_none_cached_count(self, tmp_path):
        """Test long format handles None cached_slide_count gracefully."""
        daily_dir = tmp_path / "daily"
        daily_dir.mkdir()

        usage = [
            {
                "event_type": "analysis_start",
                "timestamp": "2026-01-20T10:00:00Z",
                "session_hash": "abc123",
                "slide_count": 2,
                "site_type": "Primary",
                "seg_config": "TCGA",
                "hf_username": "user1",
            },
            {
                "event_type": "analysis_complete",
                "timestamp": "2026-01-20T10:05:00Z",
                "success": True,
                "duration_sec": 120,
                "slide_count": 2,
                # cached_slide_count is None (not present in event)
            },
        ]

        file_path = daily_dir / "usage_2026-01-20.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for event in usage:
                f.write(json.dumps(event) + "\n")

        # Should not raise TypeError
        report_text = generate_text_report(tmp_path, long=True)
        report_html = generate_html_report(tmp_path, long=True)

        # Should show analysis but without cached info
        assert "Analysis 1:" in report_text
        assert "Status: Success" in report_text
        assert "Duration: 120.0s" in report_text
        assert "Cached slides:" not in report_text  # Should be omitted when None

        assert "Success" in report_html
        assert "120.0s" in report_html


class TestReportAccuracy:
    """Uptime within the day, every session counted, stops are not failures."""

    def _write(self, tmp_path, kind, date, events):
        daily = tmp_path / "daily"
        daily.mkdir(exist_ok=True)
        with open(daily / f"{kind}_{date}.jsonl", "a", encoding="utf-8") as f:
            for event in events:
                f.write(json.dumps(event) + "\n")

    def _hb(self, start, uptime_h, event_type="heartbeat", rate=0.6):
        return {
            "event_type": event_type,
            "app_start_time": start,
            "uptime_sec": uptime_h * 3600,
            "analysis_time_sec": 0,
            "analysis_count": 0,
            "hourly_rate": rate,
        }

    def test_a_long_running_session_counts_only_the_days_hours(self, tmp_path):
        """Up since 5 days ago: the day's report used to show 124 hours."""
        start = "2026-12-03T00:00:00Z"
        self._write(
            tmp_path,
            "session",
            "2026-12-08",
            [self._hb(start, 100), self._hb(start, 112), self._hb(start, 124)],
        )
        report = generate_text_report(tmp_path, date="2026-12-08")
        assert "Total uptime: 24.00 hours" in report
        assert "Estimated cost: $14.40 (@ $0.6/hr)" in report

    def test_running_and_ended_sessions_are_both_counted(self, tmp_path):
        """A deploy ends one session and starts another the same day."""
        old, new = "2026-12-07T10:00:00Z", "2026-12-08T13:00:00Z"
        self._write(
            tmp_path,
            "session",
            "2026-12-08",
            [
                self._hb(old, 14),
                self._hb(old, 27, "app_shutdown"),  # 13 h that day
                self._hb(new, 0, "app_start"),
                self._hb(new, 11),  # 11 h
            ],
        )
        report = generate_text_report(tmp_path, date="2026-12-08")
        assert "Total uptime: 24.00 hours" in report
        assert "App starts: 1 (deploys or restarts)" in report
        assert "App sessions: 2 (1 still running)" in report

    def test_a_cancel_is_not_a_failure(self, tmp_path):
        self._write(
            tmp_path,
            "failure",
            "2026-12-08",
            [
                {
                    "error_type": "AnalysisStopped",
                    "error_message": "Analysis cancelled.",
                    "error_stage": "analysis_pipeline",
                }
            ],
        )
        report = generate_text_report(tmp_path, date="2026-12-08")
        assert "=== NO FAILURES ===" in report
        assert "Stopped by the user or a time limit: 1" in report
        html = generate_html_report(tmp_path, date="2026-12-08")
        assert "<h2>Failures" not in html and "Stopped by the user" in html


def test_a_killed_session_is_not_counted_as_running(tmp_path):
    """Containers are killed, never shut down: only a session active near the
    end of the window is still running."""
    daily = tmp_path / "daily"
    daily.mkdir()

    def hb(start, ts, uptime_h):
        return {
            "event_type": "heartbeat",
            "app_start_time": start,
            "timestamp": ts,
            "uptime_sec": uptime_h * 3600,
            "analysis_time_sec": 0,
            "analysis_count": 0,
            "hourly_rate": 0.6,
        }

    old, new = "2026-12-07T10:00:00Z", "2026-12-08T13:00:00Z"
    events = [
        hb(old, "2026-12-08T00:05:00Z", 14.1),
        hb(old, "2026-12-08T12:55:00Z", 26.9),  # killed by the deploy
        hb(new, "2026-12-08T13:05:00Z", 0.1),
        hb(new, "2026-12-08T23:55:00Z", 10.9),
    ]
    (daily / "session_2026-12-08.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events) + "\n"
    )
    report = generate_text_report(tmp_path, date="2026-12-08")
    assert "App sessions: 2 (1 still running)" in report
    html = generate_html_report(tmp_path, date="2026-12-08")
    assert "2 (1 still running)" in html


def test_failed_hf_download_exits_instead_of_reporting_nothing(capsys):
    """A failed download (e.g. no HF_TOKEN) used to produce a report from an
    empty folder: an email with headers only and "NO FAILURES"."""
    import telemetry_report

    with (
        patch.object(telemetry_report, "download_from_hf", return_value=False),
        patch.object(sys, "argv", ["telemetry_report.py", "--hf-repo", "org/repo"]),
    ):
        with pytest.raises(SystemExit) as exc:
            telemetry_report.main()
    assert exc.value.code == 1
    assert "Failed to download telemetry data from org/repo" in capsys.readouterr().err
