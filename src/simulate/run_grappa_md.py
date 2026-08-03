"""
Run unbiased (non-MELD) OpenMM MD replicate(s) of a system using the Grappa force field
with implicit solvent.

Builds the OpenMM System directly with ForceField.createSystem() + grappa.OpenmmGrappa's
parametrize_system() -- the pattern from Grappa-OpenMM.ipynb (graeter-group/grappa's official
OpenMM usage example) -- rather than going through MELD's GrappaSystemBuilder wrapper, so this
script has no meld/mpi4py dependency at all.

Physical conditions match the old MELD calculations for this system
(/orange/alberto.perezant/imesh.ranaweera/test_softwares/test_grappa/systems/1POU/setup_grappa.py):
implicit GBn2 solvent (amber14/protein.ff14SB.xml + implicit/gbn2.xml base forcefield),
grappa-1.4.0, 300K, 2fs timestep with HBonds constraints, CutoffNonPeriodic/1nm, no COM-motion
removal (matches that run's GrappaOptions default; there's no confining restraint here to bound
drift the way MELD's was, but implicit-solvent COM drift is physical, not a stability issue). No
replica ladder, no MELD restraints -- just plain MD.

System-agnostic: --system-id names a subdirectory under data/simulations/ containing exactly one
.pdb (e.g. data/simulations/1POU/1pou.pdb); output goes to
data/simulations/<system-id>/replicate_<i>/{trajectory.dcd,simulation.log,checkpoint.chk}.

Default (no --replicate): launches --n-replicates (default 3) replicates in parallel worker
processes, one per GPU (CUDA DeviceIndex 0..n-1) -- one `python run_grappa_md.py --system-id X`
call produces the full set. Pass --replicate to run just a single one instead (e.g. from a SLURM
array task, or to resume one replicate that failed independently of the others).

Checkpoints every --checkpoint-interval-ns (default 1 ns) to checkpoint.chk + progress.json in
each replicate's out-dir, so a run interrupted by a SLURM time limit or preemption resumes where
it left off on resubmission instead of restarting.
"""

import argparse
import glob
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import openmm as mm
from openmm import unit
from openmm.app import (
    CutoffNonPeriodic,
    DCDReporter,
    ForceField,
    HBonds,
    PDBFile,
    Simulation,
    StateDataReporter,
)
from grappa import OpenmmGrappa

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SIMULATIONS_ROOT = os.path.join(REPO_ROOT, "data", "simulations")

BASE_FORCEFIELD_FILES = ["amber14/protein.ff14SB.xml", "implicit/gbn2.xml"]
GRAPPA_MODEL_TAG = "grappa-1.4.0"
NONBONDED_CUTOFF = 1.0 * unit.nanometer
FRICTION = 1.0 / unit.picosecond


def resolve_pdb(system_id, pdb_arg):
    if pdb_arg:
        return pdb_arg
    system_dir = os.path.join(SIMULATIONS_ROOT, system_id)
    matches = sorted(glob.glob(os.path.join(system_dir, "*.pdb")))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one .pdb under {system_dir}, found {len(matches)}: {matches}. "
            f"Pass --pdb explicitly to disambiguate."
        )
    return matches[0]


def build_simulation(pdb_path, temperature_k, timestep_fs, platform_name, device_index=None):
    pdb = PDBFile(str(pdb_path))
    topology = pdb.topology

    forcefield = ForceField(*BASE_FORCEFIELD_FILES)
    system = forcefield.createSystem(
        topology,
        nonbondedMethod=CutoffNonPeriodic,
        nonbondedCutoff=NONBONDED_CUTOFF,
        constraints=HBonds,
        removeCMMotion=False,
    )

    grappa_ff = OpenmmGrappa.from_tag(GRAPPA_MODEL_TAG)
    system = grappa_ff.parametrize_system(system, topology)

    integrator = mm.LangevinIntegrator(temperature_k * unit.kelvin, FRICTION, timestep_fs * unit.femtoseconds)

    platform = mm.Platform.getPlatformByName(platform_name)
    properties = {}
    if platform_name == "CUDA":
        properties["Precision"] = "mixed"
        if device_index is not None:
            properties["DeviceIndex"] = str(device_index)

    simulation = Simulation(topology, system, integrator, platform, properties)
    simulation.context.setPositions(pdb.positions)
    return simulation


def run_replicate(pdb_path, out_dir, seed, temperature_k, timestep_fs, total_time_ns,
                   report_interval_ps, checkpoint_interval_ns, platform_name, device_index=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = out_dir / "checkpoint.chk"
    progress_path = out_dir / "progress.json"
    dcd_path = out_dir / "trajectory.dcd"
    log_path = out_dir / "simulation.log"

    total_steps = int(round(total_time_ns * 1.0e6 / timestep_fs))
    report_interval_steps = int(round(report_interval_ps * 1.0e3 / timestep_fs))
    checkpoint_interval_steps = int(round(checkpoint_interval_ns * 1.0e6 / timestep_fs))

    simulation = build_simulation(pdb_path, temperature_k, timestep_fs, platform_name, device_index)
    simulation.integrator.setRandomNumberSeed(seed)

    resuming = checkpoint_path.exists() and progress_path.exists()
    if resuming:
        completed_steps = json.loads(progress_path.read_text())["completed_steps"]
        print(f"Resuming from checkpoint at step {completed_steps}/{total_steps}")
        simulation.loadCheckpoint(str(checkpoint_path))
        simulation.currentStep = completed_steps
    else:
        completed_steps = 0
        print("Minimizing energy...")
        simulation.minimizeEnergy()
        simulation.context.setVelocitiesToTemperature(temperature_k * unit.kelvin, seed)
        state = simulation.context.getState(getEnergy=True)
        print(f"Post-minimization potential energy: {state.getPotentialEnergy()}")

    simulation.reporters.append(DCDReporter(str(dcd_path), report_interval_steps, append=resuming))
    simulation.reporters.append(
        StateDataReporter(
            str(log_path), report_interval_steps, step=True, time=True,
            potentialEnergy=True, kineticEnergy=True, temperature=True, speed=True, append=resuming,
        )
    )

    remaining_steps = total_steps - completed_steps
    print(f"Running {remaining_steps} steps ({(remaining_steps * timestep_fs) / 1.0e6:.3f} ns) "
          f"in chunks of {checkpoint_interval_steps} steps, platform={platform_name}, "
          f"device_index={device_index}, seed={seed}")

    start_time = time.time()
    while completed_steps < total_steps:
        step_chunk = min(checkpoint_interval_steps, total_steps - completed_steps)
        simulation.step(step_chunk)
        completed_steps += step_chunk
        simulation.saveCheckpoint(str(checkpoint_path))
        progress_path.write_text(json.dumps({"completed_steps": completed_steps, "total_steps": total_steps}))
        elapsed_min = (time.time() - start_time) / 60.0
        print(f"Checkpoint: {completed_steps}/{total_steps} steps ({elapsed_min:.1f} min elapsed)")

    print("Done.")


def _replicate_worker(replicate, kwargs):
    """multiprocessing target -- runs in a freshly-spawned process (own CUDA context)."""
    try:
        run_replicate(**kwargs)
    except Exception:
        print(f"[replicate {replicate}] FAILED", file=sys.stderr)
        raise


def run_all_replicates(system_id, pdb_arg, out_root_arg, n_replicates, seed_arg, temperature_k,
                        timestep_fs, total_time_ns, report_interval_ps, checkpoint_interval_ns,
                        platform_name):
    pdb_path = resolve_pdb(system_id, pdb_arg)
    out_root = out_root_arg or os.path.join(SIMULATIONS_ROOT, system_id)

    ctx = multiprocessing.get_context("spawn")
    processes = []
    for i in range(n_replicates):
        kwargs = dict(
            pdb_path=pdb_path,
            out_dir=os.path.join(out_root, f"replicate_{i}"),
            seed=seed_arg if seed_arg is not None else 1000 + i,
            temperature_k=temperature_k,
            timestep_fs=timestep_fs,
            total_time_ns=total_time_ns,
            report_interval_ps=report_interval_ps,
            checkpoint_interval_ns=checkpoint_interval_ns,
            platform_name=platform_name,
            device_index=i if platform_name == "CUDA" else None,
        )
        p = ctx.Process(target=_replicate_worker, args=(i, kwargs), name=f"replicate-{i}")
        p.start()
        processes.append(p)

    failed = []
    for p in processes:
        p.join()
        if p.exitcode != 0:
            failed.append(p.name)

    if failed:
        raise SystemExit(f"Replicate(s) failed: {', '.join(failed)} -- see per-replicate simulation.log")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system-id", required=True, help="e.g. 1POU -- looked up under data/simulations/<system-id>/")
    parser.add_argument("--pdb", default=None, help="Default: the single .pdb under data/simulations/<system-id>/")
    parser.add_argument("--out-root", default=None, help="Default: data/simulations/<system-id>/")
    parser.add_argument("--replicate", type=int, default=None,
                         help="Run only this replicate index (e.g. from a SLURM array task). "
                              "Default: run all --n-replicates in parallel, one GPU each.")
    parser.add_argument("--n-replicates", type=int, default=3)
    parser.add_argument("--seed", type=int, default=None, help="Default: 1000 + replicate")
    parser.add_argument("--temperature-k", type=float, default=300.0)
    parser.add_argument("--timestep-fs", type=float, default=2.0)
    parser.add_argument("--total-time-ns", type=float, default=1000.0, help="1000 ns = 1 microsecond")
    parser.add_argument("--report-interval-ps", type=float, default=10.0)
    parser.add_argument("--checkpoint-interval-ns", type=float, default=1.0)
    parser.add_argument("--platform", default="CUDA", choices=["CUDA", "OpenCL", "CPU", "Reference"])
    args = parser.parse_args()

    if args.replicate is not None:
        pdb_path = resolve_pdb(args.system_id, args.pdb)
        out_root = args.out_root or os.path.join(SIMULATIONS_ROOT, args.system_id)
        run_replicate(
            pdb_path=pdb_path,
            out_dir=os.path.join(out_root, f"replicate_{args.replicate}"),
            seed=args.seed if args.seed is not None else 1000 + args.replicate,
            temperature_k=args.temperature_k,
            timestep_fs=args.timestep_fs,
            total_time_ns=args.total_time_ns,
            report_interval_ps=args.report_interval_ps,
            checkpoint_interval_ns=args.checkpoint_interval_ns,
            platform_name=args.platform,
            device_index=None,
        )
    else:
        run_all_replicates(
            system_id=args.system_id,
            pdb_arg=args.pdb,
            out_root_arg=args.out_root,
            n_replicates=args.n_replicates,
            seed_arg=args.seed,
            temperature_k=args.temperature_k,
            timestep_fs=args.timestep_fs,
            total_time_ns=args.total_time_ns,
            report_interval_ps=args.report_interval_ps,
            checkpoint_interval_ns=args.checkpoint_interval_ns,
            platform_name=args.platform,
        )


if __name__ == "__main__":
    main()
