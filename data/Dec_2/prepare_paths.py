"""Regenerate and verify the frozen synthetic inputs used in the Step 2 workbook.

From the repository root, run: python data/Dec_2/prepare_paths.py
The command writes workbook-ready JSON and does not initialize an optimizer.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[2]
FROZEN = REPO / "experiments" / "inputs"
DEFAULT_OUTPUT = REPO / "data" / "Dec_2" / "outputs" / "synthetic_inputs.json"

# Aggregate from the archived synthetic study run manifest for this design.
BUDGET_PILOT = {"cap": 119.25, "pilot_above_cap": 21, "pilot_n": 32}

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "study"))
from model.domain import ModelInputs
from season_design import synthetic_path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def prepare_inputs():
    config_path = FROZEN / "design.json"
    effective_path = FROZEN / "effective_inputs.json"
    hashes_path = FROZEN / "season_path_hashes.csv"
    manifest = json.loads((FROZEN / "freeze_manifest.json").read_text())
    for source in (config_path, effective_path, hashes_path):
        verify(digest(source) == manifest["input_sha256"][source.name],
               f"Archived input checksum differs for {source.name}")

    config = json.loads(config_path.read_text())
    effective = json.loads(effective_path.read_text())
    archived = {}
    with hashes_path.open(newline="") as source:
        for row in csv.DictReader(source):
            key = (int(row["season_id"]), row["uncertainty"])
            verify(key not in archived, f"Duplicate archived path key: {key}")
            archived[key] = row["path_sha256"]

    inputs = ModelInputs.from_dict(effective["model"])
    harvest = list(range(inputs.harvest_start, inputs.harvest_end + 1))
    recipe = config["synthetic"]
    volume_levels = [sum(recipe["ripening_template"]) * multiplier
                     for multiplier in recipe["volume_multipliers"]]
    initial_forecasts = tuple(
        recipe["ripening_template"][week - inputs.harvest_start] if week in harvest else 0
        for week in range(inputs.final_week + 1)
    )
    levels = effective["uncertainty_conditions"]
    group = manifest["group"]
    total_counts = Counter()
    records = []
    index = []

    for season in range(config["samples"][group]):
        crop_paths = {}
        for level, dispersion in levels.items():
            path = synthetic_path(inputs, config, group, season, dispersion=dispersion)
            key = (season, level)
            checksum = path.content_hash
            verify(checksum == archived.get(key), f"Generated path checksum differs for {key}")
            verify(path.initial_forecasts == initial_forecasts and not any(path.initial_revisions),
                   f"Initial forecast information differs for {key}")
            volume = sum(obs.ripe for obs in path.observations)
            verify(any(abs(volume - expected) < 1e-9 for expected in volume_levels),
                   f"Unexpected seasonal crop volume for {key}")
            rounded_volume = round(volume, 8)
            last_domestic = inputs.domestic_initial
            for obs in path.observations:
                location = f"{key}, week {obs.week}"
                verify(0 <= obs.domestic <= last_domestic,
                       f"Invalid domestic worker count for {location}")
                if obs.week <= inputs.harvest_start:
                    verify(obs.domestic == inputs.domestic_initial,
                           f"Domestic attrition begins before the first harvest transition for {location}")
                last_domestic = obs.domestic
                verify(not obs.weather and not obs.domestic_forecasts,
                       f"Unexpected external weather or domestic forecast for {location}")
                verify(obs.ripe >= 0 and (obs.week in harvest or obs.ripe == 0),
                       f"Invalid ripe-tree count for {location}")
                verify(all(f >= 0 and (f == 0 or (week > obs.week and week in harvest))
                           for week, f in enumerate(obs.forecasts)),
                       f"Invalid dated crop forecast for {location}")
                records.append([
                    level, season, obs.week, obs.ripe, obs.domestic,
                    *[obs.forecasts[week] if week > obs.week else None for week in harvest],
                    *[inputs.domestic_plan_input(obs, week) if week > obs.week else None
                      for week in harvest],
                ])
            crop_paths[level] = [(obs.ripe, obs.forecasts) for obs in path.observations]
            index.append([level, season, rounded_volume, last_domestic, checksum])
            total_counts[level, rounded_volume] += 1
        verify(crop_paths["lower"] == crop_paths["higher"],
               f"Crop paths differ between domestic uncertainty settings for season {season}")

    verify(len(index) == len(archived) == manifest["paths"], "Path count differs from the archive")
    verify(len(records) == len(index) * inputs.final_week, "Weekly record count is incomplete")
    verify(len({tuple(row[:3]) for row in records}) == len(records), "Duplicate weekly record key")
    verify(len(index) * 2 == manifest["policy_seasons"], "Planned policy-season count differs")
    for window, candidate in zip(effective["benchmark_windows"], inputs.candidates, strict=True):
        verify(window["start"] - inputs.lead_time == window["cutoff"],
               f"Hiring cutoff differs for batch {candidate.label}")
        verify(window["end"] - window["start"] + 1 == candidate.reference_duration,
               f"Duration differs for batch {candidate.label}")

    return {
        "config": config,
        "effective": effective,
        "manifest": manifest,
        "budget": BUDGET_PILOT,
        "numpy_version": np.__version__,
        "harvest": harvest,
        "records": records,
        "index": index,
        "checks": {
            "hash_matches": len(index),
            "crop_matches": config["samples"][group],
            "input_weeks": len(records),
            "volumes": [[level, volume, count]
                        for (level, volume), count in sorted(total_counts.items())],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Destination for the workbook-ready JSON")
    args = parser.parse_args()

    payload = prepare_inputs()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")),
                           encoding="utf-8")
    checks = payload["checks"]
    print(f"{checks['hash_matches']} archived paths matched. "
          f"{checks['input_weeks']} verified weekly records. "
          f"{checks['crop_matches']} cross-dispersion crop pairings matched. "
          f"Wrote {args.output}")


if __name__ == "__main__":
    main()
