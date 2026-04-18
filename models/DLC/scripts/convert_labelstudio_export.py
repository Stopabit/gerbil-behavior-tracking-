#!/usr/bin/env python3
"""
Convert a Label Studio keypoint export (JSON) into DeepLabCut label files.

Usage:
    python scripts/convert_labelstudio_export.py \
        --export ../../project_1_export.json \
        --project .

The script reads bodyparts/scorer from config.yaml, writes
CollectedData_<scorer>.csv/h5 into each labeled-data/<video> folder.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Tuple

import pandas as pd
import yaml


def decode_image_path(url: str) -> str:
    """Extract the local file path from a Label Studio data URL."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme or parsed.query:
        query = urllib.parse.parse_qs(parsed.query)
        candidate = query.get("d", [parsed.path])[0]
        decoded = urllib.parse.unquote(candidate)
    else:
        decoded = urllib.parse.unquote(url)

    # Label Studio export may omit the leading slash.
    if decoded.startswith("Users/"):
        decoded = "/" + decoded
    return decoded


def load_config(project_root: Path) -> Tuple[str, Iterable[str]]:
    cfg = yaml.safe_load((project_root / "config.yaml").read_text())
    return cfg["scorer"], cfg["bodyparts"]


def convert_annotation_json(
    export_path: Path, project_root: Path, scorer: str, bodyparts: Iterable[str]
) -> Dict[Path, pd.DataFrame]:
    bodyparts = list(bodyparts)
    data = json.loads(export_path.read_text())
    grouped: Dict[Path, list[Tuple[Path, Dict[str, Tuple[float, float]]]]] = defaultdict(list)

    for task in data:
        image_url = task.get("data", {}).get("$undefined$")
        if not image_url:
            continue
        abs_image = Path(decode_image_path(image_url)).expanduser()
        try:
            rel_image = abs_image.resolve().relative_to(project_root.resolve())
        except ValueError:
            raise SystemExit(f"Image {abs_image} is outside project root {project_root}")

        coords = {bp: (float("nan"), float("nan")) for bp in bodyparts}
        filled = False

        for ann in task.get("annotations", []):
            for result in ann.get("result", []):
                if result.get("type") != "keypointlabels":
                    continue
                labels = result.get("value", {}).get("keypointlabels") or []
                if not labels:
                    continue
                label = labels[0]
                if label not in coords:
                    continue

                width = result.get("original_width") or result["value"].get("original_width")
                height = result.get("original_height") or result["value"].get("original_height")
                x_pct = result["value"]["x"]
                y_pct = result["value"]["y"]
                coords[label] = (x_pct / 100.0 * width, y_pct / 100.0 * height)
                filled = True

        if filled:
            grouped[rel_image.parent].append((rel_image, coords))

    if not grouped:
        raise SystemExit(f"No labeled frames found in {export_path}")

    frames: Dict[Path, pd.DataFrame] = {}
    header_arrays = ([], [], [])
    for bp in bodyparts:
        header_arrays[0].extend([scorer, scorer])
        header_arrays[1].extend([bp, bp])
        header_arrays[2].extend(["x", "y"])
    columns = pd.MultiIndex.from_arrays(header_arrays, names=["scorer", "bodyparts", "coords"])

    for folder, items in grouped.items():
        items.sort(key=lambda tpl: tpl[0])  # stable ordering by filename
        index, rows = [], []
        for rel_image, coords in items:
            index.append(str(rel_image))
            row: list[float] = []
            for bp in bodyparts:
                row.extend(coords[bp])
            rows.append(row)

        df = pd.DataFrame(rows, index=index, columns=columns)
        df.index.name = "scorer"
        frames[folder] = df

    return frames


def write_outputs(frames: Dict[Path, pd.DataFrame], project_root: Path, scorer: str) -> None:
    for folder, df in frames.items():
        out_dir = project_root / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / f"CollectedData_{scorer}.csv"
        h5_path = out_dir / f"CollectedData_{scorer}.h5"
        df.to_csv(csv_path)
        df.to_hdf(h5_path, key="df_with_missing")
        print(f"Wrote {csv_path.relative_to(project_root)} ({len(df)} frames)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True, help="Path to Label Studio JSON export")
    parser.add_argument("--project", type=Path, default=Path("."), help="Path to DLC project root")
    parser.add_argument("--scorer", type=str, default=None, help="Override scorer name from config.yaml")
    args = parser.parse_args()

    project_root = args.project.resolve()
    scorer, bodyparts = load_config(project_root)
    if args.scorer:
        scorer = args.scorer

    frames = convert_annotation_json(args.export.resolve(), project_root, scorer, bodyparts)
    write_outputs(frames, project_root, scorer)


if __name__ == "__main__":
    sys.exit(main())
