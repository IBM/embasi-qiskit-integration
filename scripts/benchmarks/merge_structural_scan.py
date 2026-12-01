#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""Merge per-geometry ``run_structural_scan.py`` results into one summary.

An LSF job array runs one geometry per task, so each task owns its own output
directory and ``summary.csv``.  This script collects those part summaries into
the single directory layout that :mod:`compare_structural_scan` expects
(``summary.csv`` + ``summary.json`` at the run root), without rerunning any
geometry.

Example::

    python scripts/benchmarks/merge_structural_scan.py \
        --parts-dir analysis/run/siesta/parts \
        --out-dir analysis/run/siesta \
        --expect 18 --allow-partial
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from run_structural_scan import SUMMARY_COLUMNS


def _number(value: object) -> float | None:
    try:
        number = float(str(value))
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parts-dir",
        type=Path,
        required=True,
        help="Directory with one subdirectory per geometry, each holding summary.csv.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Destination for the merged summary.csv and summary.json.",
    )
    parser.add_argument(
        "--expect",
        type=int,
        default=None,
        help="Expected number of successful geometries; report/count missing ones.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Exit 0 even when fewer than --expect geometries succeeded.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    parts_dir = args.parts_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    summaries = sorted(parts_dir.glob("*/summary.csv"))
    if not summaries:
        raise SystemExit(f"no per-geometry summaries under {parts_dir}")

    rows: dict[str, dict[str, str]] = {}
    metadata: dict[str, object] = {}
    for summary in summaries:
        with summary.open(newline="") as fh:
            for row in csv.DictReader(fh):
                stem = row.get("stem")
                if stem:
                    rows[stem] = dict(row)
        meta_path = summary.parent / "summary.json"
        if not metadata and meta_path.is_file():
            metadata = json.loads(meta_path.read_text()).get("metadata", {})

    if not rows:
        raise SystemExit(f"no rows in the summaries under {parts_dir}")

    ordered = sorted(
        rows.values(),
        key=lambda row: (_number(row.get("distance")) or 0.0, row["stem"]),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "summary.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in ordered:
            writer.writerow({key: row.get(key, "") for key in SUMMARY_COLUMNS})
    with (out_dir / "summary.json").open("w") as fh:
        json.dump({"metadata": metadata, "rows": ordered}, fh, indent=2, sort_keys=True)

    ok = [row for row in ordered if row.get("status") in {"ok", "cached"}]
    failed = [row for row in ordered if row.get("status") not in {"ok", "cached"}]
    print(
        f"merged {len(ordered)} geometries from {len(summaries)} parts: "
        f"{len(ok)} ok/cached, {len(failed)} failed",
        flush=True,
    )
    for row in failed:
        print(f"  failed: {row['stem']} (returncode={row.get('returncode', '')})", flush=True)

    if args.expect is not None and len(ok) < args.expect:
        print(
            f"only {len(ok)} of {args.expect} expected geometries succeeded",
            file=sys.stderr,
            flush=True,
        )
        if not args.allow_partial:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
