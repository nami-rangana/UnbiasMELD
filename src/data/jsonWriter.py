"""
Register a MELD system (topology + trajectories + MBAR thermodynamic metadata)
into data/trajList.json.

Reads per-replica alpha/temperature/restraint-weight directly from the MELD
DataStore (datavault) -- the same quantities extract_meld_data.py computes --
without running the expensive per-frame energy extraction.

MELD's adaptive ladder optimization (EqualAcceptanceAdaptor,
meld/remd/adaptor.py) can reassign which alpha a replica index carries
during the early part of a run, to equalize adjacent swap-acceptance rates.
Before it stabilizes, "replica index" doesn't correspond to a fixed
thermodynamic state, so alpha/temperature/restraint_weight here are read at
the *stabilized* ladder (see _detect_ladder_stable_step), not step 1's --
and the step at which it stabilizes is stored per-system as
ladder_stable_step, so downstream MBAR analysis (src/data/mbar_calc.py) can
exclude the pre-stabilization steps.
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TRAJLIST_PATH = os.path.join(REPO_ROOT, "data", "trajList.json")


def resolve_trajectories(pattern):
    """Expand a pattern with one '*' (e.g. 'traj.*.nc') into files sorted by replica index."""
    if pattern.count("*") != 1:
        raise ValueError("Trajectory pattern must contain exactly one '*' placeholder, e.g. 'traj.*.nc'")

    matches = glob.glob(pattern)
    if not matches:
        raise FileNotFoundError(f"No trajectory files found for pattern: {pattern}")

    prefix, suffix = pattern.split("*", 1)
    token_re = re.compile(re.escape(prefix) + r"(.*)" + re.escape(suffix) + r"$")

    def sort_key(path):
        m = token_re.match(path)
        token = m.group(1) if m else path
        return (0, int(token)) if token.isdigit() else (1, token)

    return sorted(matches, key=sort_key)


def _find_representative_restraint_scaler(system):
    """Return the restraint scaler shared by the most restraints on `system`,
    preferring one whose output actually varies with alpha.

    Restraint scalers vary by subtype (ConstantScaler, LinearScaler,
    NonLinearScaler, ...) and store their parameters as private attributes
    (e.g. NonLinearScaler._alpha_min, not .alpha_min), so rather than
    detecting a subtype and reimplementing its formula, this calls the
    scaler object directly -- `scaler_obj(alpha)` -- which works for any
    subtype. Restraint-count is used as a tie-breaker to pick the scaler
    that governs most of the system's restraints; ConstantScaler-type
    entries (output doesn't change with alpha) are skipped since they
    represent "always on", not something being annealed across the ladder.
    """
    restraints_to_check = []
    if hasattr(system.restraints, "_selective_collections"):
        for coll in system.restraints._selective_collections:
            for group in coll.groups:
                restraints_to_check.extend(group.restraints)

    scaler_counts = {}
    scaler_by_id = {}
    for rest in restraints_to_check:
        scaler_obj = getattr(rest, "scaler", None)
        if scaler_obj is None:
            continue
        key = id(scaler_obj)
        scaler_counts[key] = scaler_counts.get(key, 0) + 1
        scaler_by_id[key] = scaler_obj

    for key, _ in sorted(scaler_counts.items(), key=lambda kv: kv[1], reverse=True):
        scaler_obj = scaler_by_id[key]
        try:
            if scaler_obj(0.0) != scaler_obj(1.0):
                return scaler_obj
        except Exception:
            continue
    return None


def _detect_ladder_stable_step(store, n_frames):
    """Find the step after which the REMD ladder's per-replica-index alpha
    assignment has stopped changing.

    MELD's EqualAcceptanceAdaptor (meld/remd/adaptor.py) can reassign which
    alpha a replica index carries during a run, to equalize adjacent
    swap-acceptance rates, on a schedule of discrete adaptation events at
    geometrically growing intervals that eventually stops. Before the last
    such event, "replica index" doesn't correspond to a fixed thermodynamic
    state at all -- MBAR needs each state's samples to come from a single
    fixed (temperature, restraint_weight), so anything before this step must
    be excluded from analysis, and temperature/restraint_weight must be
    evaluated at the *stabilized* alpha, not step 1's.

    Uses binary search (O(log n) reads of the lightweight per-step alpha
    array) exploiting that once the ladder freezes, it stays frozen for the
    rest of the run.

    n_frames (from max_safe_frame) is a block-aligned upper bound that can
    be one block ahead of the actual last written step; probe downward for
    the true last readable step before anchoring the search on it.
    """
    last_step = n_frames
    while last_step > 0:
        try:
            final_alphas = np.asarray(store.load_alphas(last_step))
            break
        except RuntimeError:
            last_step -= 1
    else:
        return 1
    n_frames = last_step

    def frozen_at(step):
        return np.allclose(np.asarray(store.load_alphas(step)), final_alphas, atol=1e-9)

    if frozen_at(1):
        return 1

    lo, hi = 1, n_frames  # invariant: frozen_at(lo) is False, frozen_at(hi) is True
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if frozen_at(mid):
            hi = mid
        else:
            lo = mid
    return hi


def extract_mbar_metadata(datavault_dir):
    """Load a MELD DataStore and return the per-replica quantities MBAR needs."""
    execution_dir = os.getcwd()
    abs_path = os.path.abspath(datavault_dir)
    target_dir = os.path.dirname(abs_path) if os.path.basename(abs_path) == "Data" else abs_path

    os.chdir(target_dir)
    try:
        import types

        # Some older MELD vaults pickle a module that may not be importable here.
        class SpoofModule(types.ModuleType):
            def __getattr__(self, name):
                class SpoofClass:
                    def __init__(self, *args, **kwargs):
                        pass

                    def __setstate__(self, state):
                        if isinstance(state, dict):
                            self.__dict__.update(state)

                SpoofClass.__name__ = name
                SpoofClass.__module__ = self.__name__
                return SpoofClass

        sys.modules["meld.system.density"] = SpoofModule("meld.system.density")

        from meld import vault

        store = vault.DataStore.load_data_store()
        store.initialize("r")

        n_replicas = store.n_replicas
        if hasattr(store, "max_safe_frame") and store.max_safe_frame > 0:
            n_frames = int(store.max_safe_frame)
        elif hasattr(store, "max_saved_step") and store.max_saved_step > 0:
            n_frames = int(store.max_saved_step)
        else:
            n_frames = None

        if n_frames is None or n_frames < 2:
            ladder_stable_step = 1
        else:
            ladder_stable_step = _detect_ladder_stable_step(store, n_frames)

        system = store.load_system()
        temp_scaler = system.temperature_scaler
        # Use the *stabilized* ladder (see _detect_ladder_stable_step), not
        # step 1's -- MELD's adaptive ladder optimization can substantially
        # reassign which alpha each replica index carries early in a run.
        alphas = [float(a) for a in store.load_alphas(ladder_stable_step)]

        try:
            from openmm import unit
        except ImportError:
            import simtk.unit as unit

        temperatures = []
        for alpha in alphas:
            t_val = temp_scaler(alpha)
            if hasattr(t_val, "value_in_unit"):
                temperatures.append(float(t_val.value_in_unit(unit.kelvin)))
            else:
                temperatures.append(float(t_val))

        representative_scaler = _find_representative_restraint_scaler(system)
        if representative_scaler is not None:
            restraint_weights = [float(representative_scaler(a)) for a in alphas]
        else:
            # No alpha-dependent restraint scaler found (e.g. no restraints, or
            # only ConstantScaler-type restraints) -- nothing is being annealed.
            restraint_weights = [1.0 for _ in alphas]
    finally:
        os.chdir(execution_dir)

    return {
        "n_replicas": n_replicas,
        "n_frames": n_frames,
        "ladder_stable_step": ladder_stable_step,
        "alphas": alphas,
        "temperatures": temperatures,
        "restraint_weights": restraint_weights,
    }


def load_trajlist(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"systems": []}


def save_trajlist(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def find_existing_system(systems, system_id, datavault):
    """Return the index of a system matching by system_id or datavault path, else None."""
    abs_datavault = os.path.abspath(datavault)
    for i, s in enumerate(systems):
        if s.get("system_id") == system_id or s.get("datavault") == abs_datavault:
            return i
    return None


def add_system(system_id, topology, trajectory_pattern, datavault, force=False):
    data = load_trajlist(TRAJLIST_PATH)
    systems = data.setdefault("systems", [])

    existing_index = find_existing_system(systems, system_id, datavault)
    if existing_index is not None:
        existing = systems[existing_index]
        if existing.get("system_id") == system_id:
            match_desc = f"system_id '{system_id}'"
        else:
            match_desc = f"datavault '{os.path.abspath(datavault)}' (already registered as system_id '{existing.get('system_id')}')"
        if not force:
            answer = input(
                f"A system with matching {match_desc} already exists in {TRAJLIST_PATH}. Overwrite it? [y/N]: "
            ).strip().lower()
            if answer != "y":
                print("Aborted: no changes made.")
                return

    trajectories = resolve_trajectories(trajectory_pattern)
    meta = extract_mbar_metadata(datavault)

    if meta["n_replicas"] != len(trajectories):
        print(
            f"Warning: found {len(trajectories)} trajectory files but the datavault "
            f"reports {meta['n_replicas']} replicas -- check the trajectory pattern."
        )

    replicas = []
    for i, traj in enumerate(trajectories):
        replicas.append(
            {
                "replica_id": i,
                "trajectory": os.path.abspath(traj),
                "alpha": meta["alphas"][i] if i < len(meta["alphas"]) else None,
                "temperature": meta["temperatures"][i] if i < len(meta["temperatures"]) else None,
                "restraint_weight": meta["restraint_weights"][i] if i < len(meta["restraint_weights"]) else None,
            }
        )

    entry = {
        "system_id": system_id,
        "topology": os.path.abspath(topology),
        "datavault": os.path.abspath(datavault),
        "trajectory_pattern": trajectory_pattern,
        "n_replicas": meta["n_replicas"],
        "n_frames": meta["n_frames"],
        "ladder_stable_step": meta["ladder_stable_step"],
        "replicas": replicas,
    }

    stable_msg = (
        f"ladder stable from step {meta['ladder_stable_step']}/{meta['n_frames']}"
        if meta["ladder_stable_step"] > 1
        else "ladder stable from step 1 (no adaptation phase detected)"
    )
    if existing_index is not None:
        systems[existing_index] = entry
        print(f"Updated system '{system_id}' ({len(replicas)} replicas, {stable_msg}) in {TRAJLIST_PATH}")
    else:
        systems.append(entry)
        print(f"Added system '{system_id}' with {len(replicas)} replicas ({stable_msg}) to {TRAJLIST_PATH}")

    save_trajlist(data, TRAJLIST_PATH)


def main():
    parser = argparse.ArgumentParser(description="Register a MELD system in data/trajList.json")
    parser.add_argument("-s", "--system-id", help="Identifier for the system, e.g. '1POU'")
    parser.add_argument("-t", "--topology", help="Path to topology file (.tpr/.top)")
    parser.add_argument(
        "-r",
        "--trajectories",
        help="Trajectory pattern with one '*' for the replica index, e.g. 'trajectorie.*.nc'",
    )
    parser.add_argument("-d", "--datavault", help="Path to the MELD DataStore ('Data') directory")
    parser.add_argument(
        "-f", "--force", action="store_true",
        help="Overwrite an existing system with the same system_id/datavault without prompting",
    )
    args = parser.parse_args()

    system_id = args.system_id or input("Enter system_id: ").strip()
    while not system_id:
        system_id = input("system_id cannot be empty. Enter system_id: ").strip()

    topology = args.topology or input("Enter path to topology file (.tpr/.top): ").strip()
    trajectory_pattern = args.trajectories or input(
        "Enter trajectory pattern, e.g. 'trajectorie.*.nc': "
    ).strip()
    datavault = args.datavault or input("Enter path to MELD datavault ('Data') directory: ").strip()

    add_system(system_id, topology, trajectory_pattern, datavault, force=args.force)


if __name__ == "__main__":
    main()
