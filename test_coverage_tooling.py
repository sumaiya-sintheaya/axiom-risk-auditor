"""Tests for the static coverage snapshot generator."""

import json
import runpy
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parent / ".github" / "scripts" / "coverage_badge.py"


def test_badge_renderer_labels_snapshot_and_threshold_color():
    render_badge = runpy.run_path(str(SCRIPT))["render_badge"]

    passing = render_badge(83.44)
    below_target = render_badge(79.99)

    assert 'aria-label="Statement snapshot: 83.4%"' in passing
    assert "<title>Statement snapshot: 83.4%</title>" in passing
    assert '#4c1' in passing
    assert '#dfb317' in below_target


def test_badge_cli_calculates_statement_coverage_from_json(
    monkeypatch, tmp_path, capsys
):
    report = tmp_path / "coverage.json"
    output = tmp_path / "coverage-badge.svg"
    report.write_text(
        json.dumps(
            {
                "totals": {
                    "covered_lines": 1537,
                    "num_statements": 1842,
                    "percent_covered": 99.0,
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys, "argv", [str(SCRIPT), str(report), str(output)]
    )

    runpy.run_path(str(SCRIPT), run_name="__main__")

    assert "83.4%" in output.read_text(encoding="utf-8")
    assert "99.0%" not in output.read_text(encoding="utf-8")
    assert "Wrote" in capsys.readouterr().out


def test_badge_cli_rejects_empty_coverage_report(
    monkeypatch, tmp_path
):
    report = tmp_path / "coverage.json"
    report.write_text(
        json.dumps(
            {
                "totals": {
                    "covered_lines": 0,
                    "num_statements": 0,
                    "percent_covered": 0,
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys, "argv", [str(SCRIPT), str(report), str(tmp_path / "badge.svg")]
    )

    with pytest.raises(ValueError, match="no measured statements"):
        runpy.run_path(str(SCRIPT), run_name="__main__")
