#!/usr/bin/env python3
"""Generate a static SVG snapshot badge from a coverage.py JSON report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def render_badge(percentage: float) -> str:
    label = "Statement snapshot"
    value = f"{percentage:.1f}%"
    label_width = 140
    value_width = max(44, 8 * len(value) + 14)
    total_width = label_width + value_width
    color = "#4c1" if percentage >= 80 else "#dfb317"
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{total_width}" height="20" role="img" aria-label="{label}: {value}">
  <title>{label}: {value}</title>
  <linearGradient id="b" x2="0" y2="100%">
    <stop offset="0" stop-color="#bbb" stop-opacity=".1"/>
    <stop offset="1" stop-opacity=".1"/>
  </linearGradient>
  <clipPath id="r"><rect width="{total_width}" height="20" rx="3" fill="#fff"/></clipPath>
  <g clip-path="url(#r)">
    <rect width="{label_width}" height="20" fill="#555"/>
    <rect x="{label_width}" width="{value_width}" height="20" fill="{color}"/>
    <rect width="{total_width}" height="20" fill="url(#b)"/>
  </g>
  <g fill="#fff" text-anchor="middle" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" font-size="11">
    <text x="{label_width / 2}" y="14">{label}</text>
    <text x="{label_width + value_width / 2}" y="14">{value}</text>
  </g>
</svg>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coverage_json", type=Path)
    parser.add_argument("output_svg", type=Path)
    args = parser.parse_args()

    payload = json.loads(args.coverage_json.read_text(encoding="utf-8"))
    totals = payload["totals"]
    statement_count = int(totals["num_statements"])
    if statement_count <= 0:
        raise ValueError("Coverage report contains no measured statements.")
    percentage = 100 * int(totals["covered_lines"]) / statement_count
    if not 0 <= percentage <= 100:
        raise ValueError("Coverage percentage must be between 0 and 100.")

    args.output_svg.write_text(render_badge(percentage), encoding="utf-8")
    print(f"Wrote {args.output_svg} from {args.coverage_json}: {percentage:.1f}%")


if __name__ == "__main__":
    main()
