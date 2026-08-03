"""MBAR reweighting of a MELD replica-exchange system.

Pulls per-frame group energies directly from a MELD DataStore (datavault),
the same way extract_meld_data.py does, then re-reduces them to every
replica's own (temperature, restraint_weight) state and runs pymbar.MBAR.

IMPORTANT: MELD's OpenMMRunner.get_group_energies() (see
meld/runner/openmm_runner.py) reports each energy group already reduced by
that *sample's own* alpha-dependent temperature:
    groups[i] = E_i_raw(x) / (R * T_own)
-- not a raw kcal/mol energy. group 0 is the base physics forces (bonded +
nonbonded; confirmed restraint-free for these systems). group 1 is MELD's
SelectivelyActiveCollection restraints specifically (force group 1, set in
meld/runner/transform/restraints/meld/meld.py) -- Confinement/COM/Cartesian
restraints, if present, live in their own separate groups (3/4/5) and are
deliberately excluded here since they aren't part of the alpha-annealed
MELD restraint ladder.

Because the same gas constant R cancels, un-reducing group i and
re-reducing it at a different state's temperature T_l is just a ratio:
    reduced_at_l = groups[i] * (T_own / T_l)

For group 1 specifically, MELD's restraint force strength is *also* scaled
by an alpha-dependent factor at the sample's own state (jsonWriter.py's
restraint_weight, matching the dominant/representative restraint scaler
found on the system -- see _find_representative_restraint_scaler there).
Re-scaling group 1 to a different state's restraint_weight is therefore a
second ratio on top of the temperature one:
    u_l_restraint_component(x) = groups[1] * (T_own/T_l) * (restraint_weight_l / restraint_weight_own)

CAVEAT: this system's restraints are a mix of scaler subtypes (e.g. some
ConstantScaler restraints alongside the ramped ones), all summed into the
single group-1 energy MELD reports -- there is no way to recover each
subtype's individual contribution from that one number. The ratio above is
exact only if group 1's restraints all shared one scaler; with a mix it's
an approximation that's exact for the dominant scaler's share and
increasingly approximate elsewhere. It's also singular as
restraint_weight_own -> 0 (a fully-unrestrained sample carries no
information about what its restraint energy *would* be under restraints),
so restraint_weight_own is floored at RESTRAINT_WEIGHT_EPS before dividing;
this makes such samples heavily (and only approximately correctly)
downweighted at strongly-restrained target states, rather than blowing up.

ADAPTIVE LADDER: MELD's EqualAcceptanceAdaptor (meld/remd/adaptor.py) can
reassign which alpha a given replica *index* carries over the course of a
run, to equalize adjacent swap-acceptance rates -- on a schedule that grows
geometrically and then stops changing. Before it stabilizes, "replica
index" is not a fixed (temperature, restraint_weight) state at all, so
those early steps can't be assigned to an MBAR state and must be excluded
via `start_step` (see jsonWriter.py's _detect_ladder_stable_step, which
finds this step and stores it in trajList.json as ladder_stable_step;
temperature_list/restraint_weight_list passed in here must reflect the
*stabilized* ladder, not step 1's).
"""

import math
import os
import sys
import types
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from pymbar import MBAR, timeseries

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

RESTRAINT_WEIGHT_EPS = 1e-6  # floor for restraint_weight_own before dividing by it


def _install_density_spoof():
    """Some MELD vaults pickle a `meld.system.density` module reference that
    isn't otherwise importable in this env; substitute a permissive stand-in
    (mirrors the hack in extract_meld_data.py / jsonWriter.py)."""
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

    sys.modules.setdefault("meld.system.density", SpoofModule("meld.system.density"))


def _worker_extract_chunk(args):
    """Reads a chunk of frames from the MELD vault. Same worker as
    extract_meld_data.py's _worker_extract_chunk."""
    target_dir, start_step, end_step, n_replicas = args
    _install_density_spoof()
    from meld import vault

    os.chdir(target_dir)
    try:
        store = vault.DataStore.load_data_store()
        store.initialize("r")
    except Exception:
        return start_step, None, None, None

    chunk_frames = end_step - start_step
    U_chunk = np.zeros((chunk_frames, n_replicas), dtype=np.float64)
    V_chunk = np.zeros((chunk_frames, n_replicas), dtype=np.float64)
    S_chunk = np.zeros(chunk_frames, dtype=np.int32)

    local_idx = 0
    for step in range(start_step, end_step):
        try:
            states = store.load_states(step)
        except Exception:
            break

        for k_rep, state in enumerate(states):
            groups = state.group_energies
            if groups is not None and len(groups) >= 7:
                U_chunk[local_idx, k_rep] = float(groups[0])  # base physics forces (force group 0)
                V_chunk[local_idx, k_rep] = float(groups[1])  # MELD SelectivelyActiveCollection restraints (force group 1)
            else:
                U_chunk[local_idx, k_rep] = np.nan
                V_chunk[local_idx, k_rep] = np.nan

        S_chunk[local_idx] = step
        local_idx += 1

    return start_step, U_chunk[:local_idx, :], V_chunk[:local_idx, :], S_chunk[:local_idx]


def _extract_energies(datavault, n_replicas, n_frames, num_workers, start_step=1):
    """Pull per-(step, replica) U(x)/V(x)/step-index from a MELD DataStore,
    for steps [start_step, n_frames].

    `start_step` skips steps before MELD's adaptive ladder optimization (if
    any -- see meld/remd/adaptor.py's EqualAcceptanceAdaptor) has stabilized;
    before that point a "replica index" doesn't correspond to a fixed
    (temperature, restraint_weight) state at all, so those steps can't be
    assigned to an MBAR state. Callers should pass trajList.json's
    ladder_stable_step here (see jsonWriter.py's _detect_ladder_stable_step).

    Returns U, V of shape (n_valid_steps, n_replicas) and S (step index) of
    shape (n_valid_steps,).
    """
    if not os.path.isdir(datavault):
        raise FileNotFoundError(f"MELD datavault not found: {datavault}")
    if start_step > n_frames:
        raise ValueError(f"start_step ({start_step}) is past n_frames ({n_frames})")

    abs_datavault = os.path.abspath(datavault)
    target_dir = (
        os.path.dirname(abs_datavault)
        if os.path.basename(abs_datavault) == "Data"
        else abs_datavault
    )

    n_usable = n_frames - start_step + 1
    U = np.zeros((n_usable, n_replicas), dtype=np.float64)
    V = np.zeros((n_usable, n_replicas), dtype=np.float64)
    S = np.zeros(n_usable, dtype=np.int32)

    chunk_size = max(1, math.ceil(n_usable / num_workers))
    tasks = []
    for i in range(num_workers):
        start = start_step + (i * chunk_size)
        end = min(start_step + (i + 1) * chunk_size, n_frames + 1)
        if start < end:
            tasks.append((target_dir, start, end, n_replicas))

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for chunk_start_step, u_res, v_res, s_res in tqdm(
            executor.map(_worker_extract_chunk, tasks),
            total=len(tasks),
            desc=f"Extracting {os.path.basename(target_dir)} energies",
        ):
            if u_res is not None and len(u_res) > 0:
                idx_start = chunk_start_step - start_step
                idx_end = idx_start + u_res.shape[0]
                U[idx_start:idx_end, :] = u_res
                V[idx_start:idx_end, :] = v_res
                S[idx_start:idx_end] = s_res

    valid = S > 0
    return U[valid], V[valid], S[valid]


def _detect_burnin(U):
    """Detect a common equilibration burn-in point across all replicas.

    MELD's first recorded frame(s) can be an unequilibrated/near-minimized
    starting structure (e.g. anomalously low physics energy relative to the
    replica's own thermal fluctuations) -- feeding that into MBAR can badly
    distort reweighting, since a single outlier sample can end up dominating
    an extrapolated (unsampled) target state's weights.

    Uses pymbar's own timeseries.detect_equilibration() (per pymbar's
    umbrella-sampling-fes example) on each replica's own physics-energy
    trace (U[:, k]) and takes the max detected t0 across replicas, so every
    replica's column can be trimmed to the same length.
    """
    n_frames, n_states = U.shape
    if n_frames < 10:
        return 0
    t0_max = 0
    for k in range(n_states):
        try:
            t0, _, _ = timeseries.detect_equilibration(U[:, k])
        except Exception:
            t0 = 0
        t0_max = max(t0_max, t0)
    return int(t0_max)


def compute_mbar_weights(
    datavault,
    temperature_list,
    restraint_weight_list,
    n_frames,
    num_workers=None,
    reference_temperature=None,
    start_step=1,
):
    """Compute MBAR importance weights for one MELD replica-exchange system.

    Parameters
    ----------
    datavault : str
        Path to the MELD DataStore ("Data" directory) for this system.
    temperature_list : sequence of float
        Temperature (K) of each replica, ordered by replica_id.
    restraint_weight_list : sequence of float
        Restraint scaling factor of each replica, ordered by replica_id.
    n_frames : int
        Number of steps recorded per replica in the datavault.
    num_workers : int, optional
        Worker processes for the HDF5 extraction (default: 4).
    reference_temperature : float, optional
        Temperature of the fully-unbiased target state (restraint_weight=0)
        that `unbiased_weights` reweights every sample to. Defaults to the
        coldest replica's temperature (min(temperature_list)).
    start_step : int, optional
        First step to use (default: 1, i.e. all recorded steps). MELD's
        adaptive ladder optimization (EqualAcceptanceAdaptor) can reassign
        which alpha a replica index carries during the early part of a run;
        before it stabilizes, "replica index" isn't a fixed MBAR state at
        all. Pass trajList.json's ladder_stable_step here (see
        jsonWriter.py's _detect_ladder_stable_step) to skip that phase --
        temperature_list/restraint_weight_list must correspond to the
        *stabilized* ladder, not step 1's.

    Returns
    -------
    dict with keys:
        temperatures : np.ndarray, shape (K,)
        restraint_weights : np.ndarray, shape (K,)
        f_k : np.ndarray, shape (K,)
            Dimensionless free energy of each replica state.
        weights : np.ndarray, shape (K, N)
            weights[k, s] is the MBAR weight of sample s at replica state k.
        log_weights : np.ndarray, shape (K, N)
        unbiased_weights : np.ndarray, shape (N,)
            p(x_s) properly MBAR-reweighted to the unbiased target state
            (reference_temperature, restraint_weight=0), normalized to sum to 1.
        log_unbiased_weights : np.ndarray, shape (N,)
        step_index : np.ndarray, shape (N,)
            MELD step number each sample s was recorded at.
        replica_id : np.ndarray, shape (N,)
            Replica slot each sample s was recorded in (0-indexed, matches
            trajList.json's per-replica trajectory ordering).
    """
    if not os.path.isdir(datavault):
        raise FileNotFoundError(f"MELD datavault not found: {datavault}")

    temperature_list = np.asarray(temperature_list, dtype=np.float64)
    restraint_weight_list = np.asarray(restraint_weight_list, dtype=np.float64)
    n_states = temperature_list.shape[0]
    if n_states < 1:
        raise ValueError("temperature_list must contain at least one temperature")
    if restraint_weight_list.shape[0] != n_states:
        raise ValueError(
            "temperature_list and restraint_weight_list must have the same length "
            f"({n_states} vs {restraint_weight_list.shape[0]})"
        )
    if n_frames < 1:
        raise ValueError("n_frames must be positive")

    num_workers = num_workers or 4
    if reference_temperature is None:
        reference_temperature = float(temperature_list.min())

    print(
        f"Extracting energies from '{datavault}' ({n_states} replicas x "
        f"{n_frames - start_step + 1} frames, steps {start_step}-{n_frames})..."
    )
    U, V, S = _extract_energies(datavault, n_states, n_frames, num_workers, start_step=start_step)
    if U.shape[0] == 0:
        raise ValueError(f"No valid frames extracted from datavault '{datavault}'")

    burnin = _detect_burnin(U)
    if burnin > 0:
        print(f"Dropping {burnin} frame(s) of equilibration burn-in (of {U.shape[0]})")
        U, V, S = U[burnin:], V[burnin:], S[burnin:]
        if U.shape[0] == 0:
            raise ValueError(f"All frames discarded as equilibration burn-in for '{datavault}'")

    # U_flat/V_flat are group_energies[0]/[1] exactly as MELD reported them:
    # already reduced by (R * T_own) at each sample's own replica temperature
    # (see module docstring). Nothing here is a raw kcal/mol energy.
    U_flat = U.reshape(-1)
    V_flat = V.reshape(-1)
    step_index = np.repeat(S, n_states)
    replica_id = np.tile(np.arange(n_states), U.shape[0])

    valid = ~np.isnan(U_flat) & ~np.isnan(V_flat)
    if not np.all(valid):
        print(f"Warning: dropping {np.count_nonzero(~valid)} frames with missing energies")
    U_flat, V_flat = U_flat[valid], V_flat[valid]
    step_index, replica_id = step_index[valid], replica_id[valid]

    n_samples = U_flat.shape[0]
    T_own_n = temperature_list[replica_id]  # shape (N,)
    w_own_n = restraint_weight_list[replica_id]  # shape (N,)
    w_own_n_safe = np.maximum(w_own_n, RESTRAINT_WEIGHT_EPS)

    # Re-reduce every sample's already-reduced group energies to each
    # candidate state k: a temperature ratio for U, plus an additional
    # restraint_weight ratio for V (see module docstring for the caveats
    # on the latter when w_own_n is small).
    ratio_T = T_own_n[None, :] / temperature_list[:, None]  # (K, N)
    ratio_W = restraint_weight_list[:, None] / w_own_n_safe[None, :]  # (K, N)
    u_kn = U_flat[None, :] * ratio_T + V_flat[None, :] * ratio_T * ratio_W
    n_k = np.bincount(replica_id, minlength=n_states).astype(np.int64)

    # Center u_kn before solving -- MBAR's free energies/weights are exactly
    # invariant to a global additive shift, but starting from a
    # better-conditioned magnitude helps the solver converge (matches
    # pymbar's own umbrella-sampling-fes example: `u_kn -= u_kn.min()`).
    u_kn_centered = u_kn - u_kn.min()

    print(f"Running MBAR over {n_states} states / {n_samples} samples...")
    # BAR-chained initialization (pairwise between adjacent states) converges
    # far more reliably than the default all-zeros guess on a wide REMD
    # ladder: adjacent replicas have decent overlap by REMD-swap-acceptance
    # design, even when far-apart states don't, and states are already
    # ordered by alpha (replica_id) here.
    mbar = MBAR(u_kn_centered, n_k, initialize="BAR")

    weights = mbar.W_nk.T  # (N, K) -> (K, N)
    with np.errstate(divide="ignore"):
        log_weights = np.log(weights)

    # Proper MBAR reweighting to the unbiased target state: augment with an
    # extra, zero-sample "state" for (reference_temperature, restraint_weight=0)
    # and warm-start from the already-solved f_k (this new column can't affect
    # the original self-consistent equations, since it carries zero samples).
    ratio_T_ref = T_own_n / reference_temperature
    u_ref_n = U_flat * ratio_T_ref  # restraint_weight=0 at the target state -> V term drops out
    u_kn_aug = np.vstack([u_kn, u_ref_n[None, :]])
    u_kn_aug_centered = u_kn_aug - u_kn_aug.min()
    n_k_aug = np.append(n_k, 0)

    mbar_aug = MBAR(u_kn_aug_centered, n_k_aug, initial_f_k=np.append(mbar.f_k, 0.0))
    unbiased_weights = mbar_aug.W_nk[:, -1]
    unbiased_weights = unbiased_weights / unbiased_weights.sum()
    with np.errstate(divide="ignore"):
        log_unbiased_weights = np.log(unbiased_weights)

    return {
        "temperatures": temperature_list,
        "restraint_weights": restraint_weight_list,
        "reference_temperature": reference_temperature,
        "f_k": mbar.f_k,
        "weights": weights,
        "log_weights": log_weights,
        "unbiased_weights": unbiased_weights,
        "log_unbiased_weights": log_unbiased_weights,
        "step_index": step_index,
        "replica_id": replica_id,
    }
