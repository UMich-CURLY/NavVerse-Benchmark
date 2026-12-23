#!/usr/bin/env python3
"""Report SR, OSR and reference-trajectory SPL for a complete benchmark500 run.

SPL is S * L / max(L, P). L is the recorded reference-trajectory length in
episodes/benchmark500_ref_traj.json and P is the runtime path_length. All 500
episodes must be present exactly once; missing results are never imputed.
"""

import argparse
import json
import math
from pathlib import Path


REFERENCE = Path(__file__).resolve().parents[1] / "episodes/benchmark500_ref_traj.json"
DOMAINS = {"grCommercial": "indoor", "vcp": "outdoor", "innout": "InNOut"}
TASKS = {"obj": "ObjNav", "place": "PlaceNav"}
GROUPS = ("all", *DOMAINS.values(), *TASKS.values())


def episode_spl(success, reference, traveled):
    if success not in (0, 1):
        raise ValueError("SPL requires binary success")
    if not success:
        return 0.0
    if reference is None:
        raise ValueError("Successful episode has no reference length for this scope")
    if not math.isfinite(traveled) or traveled < 0:
        raise ValueError("SPL requires a finite, nonnegative path_length")
    longest = max(reference, traveled)
    return reference / longest if longest else 1.0


def score(records, lengths):
    labels = [record["episode_label"] for record in records]
    if len(labels) != len(set(labels)) or set(labels) != set(lengths):
        raise ValueError(f"Expected the {len(lengths)} benchmark500 episodes exactly once; "
                         f"got {len(labels)} records, {len(set(labels) & set(lengths))} of them valid labels")
    scopes = {record["instruction_type"] for record in records}
    if len(scopes) != 1 or not scopes <= {"target", "vln"}:
        raise ValueError(f"Expected one instruction type, target or vln; got {sorted(scopes)}")
    scope = scopes.pop()
    groups = {name: [] for name in GROUPS}
    for record in records:
        label = record["episode_label"]
        success = float(record["success"])
        row = (success, float(record["oracle_success"]),
               episode_spl(success, lengths[label][scope], float(record["path_length"])))
        for name in ("all", DOMAINS[label.split("_")[0]], TASKS[record["target_type"]]):
            groups[name].append(row)
    return scope, {
        name: {"episodes": len(rows), **{metric: 100 * sum(row[i] for row in rows) / len(rows)
                                          for i, metric in enumerate(("SR", "OSR", "SPL"))}}
        for name, rows in groups.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="result.json written by the evaluator")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    lengths = json.loads(args.reference.read_text())["lengths_m"]
    scope, summary = score(json.loads(args.result.read_text()), lengths)
    print(f"Instruction type: {scope}\n\n| Split | Episodes | SR | OSR | SPL (ref. traj.) |\n|---|---:|---:|---:|---:|")
    for name, row in summary.items():
        print(f"| {name} | {row['episodes']} | {row['SR']:.1f} | {row['OSR']:.1f} | {row['SPL']:.1f} |")


if __name__ == "__main__":
    main()
