"""Run MBAR reweighting for each registered MELD system in data/trajList.json.

Groups the registry's systems by (protein, state) -- derived from system_id
as "<protein>_<state>", falling back to state="default" when system_id has
no "_" -- since MBAR must be run independently per simulation set even if a
future registry ends up with multiple entries for the same protein. Each
group's replicas are handed to compute_mbar_weights, and the resulting
per-sample log-weights are saved to data/processed/<system_id>_logweights.parquet.

Groups whose output parquet already exists are skipped, so re-running only
processes newly-registered systems. Independent groups run in parallel via
joblib.

Each system's ladder_stable_step (see jsonWriter.py) is used as the first
usable step, to exclude MELD's adaptive-ladder-optimization phase (during
which "replica index" isn't a fixed thermodynamic state).

NOTE: only the first system in data/trajList.json is processed for now
(see SYSTEM_LIMIT below) -- drop that slice once ready to run the full
registry.

Usage (PYTHONPATH must be cleared -- see CLAUDE.md):
    PYTHONPATH= env/bin/python src/data/run_mbar.py
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from mbar_calc import compute_mbar_weights

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TRAJLIST_PATH = os.path.join(REPO_ROOT, "data", "trajList.json")
PROCESSED_DIR = os.path.join(REPO_ROOT, "data", "processed")

SYSTEM_LIMIT = 1  # process only the first registered system for now


def _group_key(system_id):
    """Split 'protein_state' -> (protein, state); systems with no '_' get
    state='default'."""
    if "_" in system_id:
        protein, state = system_id.split("_", 1)
    else:
        protein, state = system_id, "default"
    return protein, state


def _output_path(system_id, test=False):
    prefix = "test_" if test else ""
    return os.path.join(PROCESSED_DIR, f"{prefix}{system_id}_logweights.parquet")


def _process_group(protein, state, systems, max_frames=None, num_workers=None):
    """Run MBAR for one (protein, state) group and save its parquet output.

    A group may in principle contain multiple trajList.json entries; each is
    processed (and saved) independently under its own system_id, since
    compute_mbar_weights operates on a single system's replica ladder.

    max_frames, if given, caps n_frames per system (a quick smoke-test slice
    of the datavault instead of the full run) and routes output to a
    'test_'-prefixed path so it can never be mistaken for -- or block -- a
    real, full-length result at the canonical output path.
    """
    results = []
    for system in systems:
        system_id = system["system_id"]
        out_path = _output_path(system_id, test=max_frames is not None)
        if os.path.exists(out_path):
            print(f"[{system_id}] already processed, skipping ({out_path})")
            results.append((system_id, "skipped"))
            continue

        replicas = sorted(system["replicas"], key=lambda r: r["replica_id"])
        temperature_list = [r["temperature"] for r in replicas]
        restraint_weight_list = [r["restraint_weight"] for r in replicas]
        # ladder_stable_step: MELD's adaptive ladder optimization can reassign
        # which alpha a replica index carries early in a run; before it
        # stabilizes, "replica index" isn't a fixed state (see jsonWriter.py's
        # _detect_ladder_stable_step and mbar_calc.py's module docstring).
        # Older trajList.json entries predating this fix default to step 1.
        start_step = system.get("ladder_stable_step", 1)
        n_frames = (
            min(system["n_frames"], start_step - 1 + max_frames) if max_frames else system["n_frames"]
        )

        print(
            f"[{system_id}] running MBAR ({protein}/{state}, {len(replicas)} replicas, "
            f"steps {start_step}-{n_frames})..."
        )
        mbar_result = compute_mbar_weights(
            datavault=system["datavault"],
            temperature_list=temperature_list,
            restraint_weight_list=restraint_weight_list,
            n_frames=n_frames,
            num_workers=num_workers,
            start_step=start_step,
        )

        os.makedirs(PROCESSED_DIR, exist_ok=True)
        df = pd.DataFrame(
            {
                "system_id": [system_id],
                "protein": [protein],
                "state": [state],
                "log_weights": [mbar_result["log_unbiased_weights"].tolist()],
                "frame_indices": [mbar_result["step_index"].tolist()],
                "replica_id": [mbar_result["replica_id"].tolist()],
                "temperature_list": [temperature_list],
            }
        )
        df.to_parquet(out_path, compression="gzip")
        print(f"[{system_id}] saved {out_path}")
        results.append((system_id, "processed"))

    return protein, state, results


def main():
    parser = argparse.ArgumentParser(description="Run MBAR reweighting over the trajList.json registry")
    parser.add_argument(
        "--max-frames", type=int, default=None,
        help="Cap n_frames per system for a quick smoke-test run (e.g. --max-frames 200); "
             "output is written to a 'test_'-prefixed parquet instead of the canonical path",
    )
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Worker processes for the per-system datavault extraction (default: 4, see mbar_calc.py)",
    )
    args = parser.parse_args()

    with open(TRAJLIST_PATH) as f:
        registry = json.load(f)

    systems = registry["systems"][:SYSTEM_LIMIT]

    groups = {}
    for system in systems:
        key = _group_key(system["system_id"])
        groups.setdefault(key, []).append(system)

    pending = {
        key: group_systems
        for key, group_systems in groups.items()
        if any(
            not os.path.exists(_output_path(s["system_id"], test=args.max_frames is not None))
            for s in group_systems
        )
    }
    if not pending:
        print("All systems already processed.")
        return

    print(f"Running MBAR for {len(pending)} group(s): {list(pending.keys())}")
    # threading, not the default loky/process backend: each group's own heavy
    # lifting already parallelizes via ProcessPoolExecutor inside
    # compute_mbar_weights, and loky's subprocess re-import of pandas breaks
    # under this HPC env's module-loaded conda setup (fresh subprocess fails
    # to load pandas's compiled C extension). Threading avoids re-importing
    # anything -- workers share the already-imported interpreter -- while
    # still overlapping I/O-bound waits across independent groups.
    outcomes = Parallel(n_jobs=-1, prefer="threads")(
        delayed(_process_group)(
            protein, state, group_systems, max_frames=args.max_frames, num_workers=args.workers
        )
        for (protein, state), group_systems in pending.items()
    )

    for protein, state, results in outcomes:
        for system_id, status in results:
            print(f"{protein}/{state} :: {system_id} -> {status}")


if __name__ == "__main__":
    main()
