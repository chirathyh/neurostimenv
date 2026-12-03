"""MPI regression for legacy ``NeuronEnv`` seed handling and cleanup (ballnstick, ~1 min).

Run with::

    mpiexec -n 2 python tests/mpi_legacy_determinism_regression.py

Mirrors how the experiment scripts use the environment: one ``MPI_VAR`` dict shared by several
environments created and closed in the same process with the same ``ENV_SEED``.

  A) same seed, no stimulation, built twice  -> EEG identical
  B) same seed, tACS arm vs. no stimulation   -> EEG identical until stimulation onset
     (up to floating-point rounding: an all-zero stimulus vs. a zero-then-pulsed one differ at ~1e-11
      relative from t=0; tolerance 1e-9. Seed problems show up as O(1) differences.)
  C) the caller's MPI_VAR seeds are unchanged after creating the environments
  D) a second environment can be created in the same process after close() (gid cleanup)

Exits with status 1 on any failure (on every rank) and 0 when all checks pass.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import traceback

from mpi4py import MPI
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from hydra import compose, initialize_config_dir  # noqa: E402

N_STEPS, ONSET_STEP = 9, 5
OFF, ARM = [0.0, 1.0], [0.07304, 8.0]
TOLERANCE = 1e-9


def make_config(output_dir):
    with initialize_config_dir(version_base=None, config_dir=str(REPOSITORY_ROOT / "configs")):
        cfg = compose(config_name="config", overrides=[
            "env=ballnstick",
            "env.network.syn_activity=true",
            "experiment.tqdm=false",
            "experiment.plot=false",
        ])
    cfg.experiment.dir = output_dir
    return cfg


def run_episode(cfg, mpi_var, seed, policy):
    from env.models.neuron.env import NeuronEnv
    from utils.utils import prep_stim_seq

    comm, rank = mpi_var["COMM"], mpi_var["RANK"]
    env = NeuronEnv(cfg, mpi_var, ENV_SEED=seed)  # the same dict is reused, as in run_mbandit.py
    window_ms = cfg.env.simulation.obs_win_len
    env.network.tstart, env.network.tstop = 0.0, window_ms * N_STEPS
    stim = prep_stim_seq(action=policy, step_size=window_ms, steps=N_STEPS, dt=env.network.dt) if rank == 0 else None
    i_stim, t_stim = comm.bcast(stim, root=0)
    eeg = env.step_n(i_stim, t_stim, stim_elec=0)
    env.close()
    comm.Barrier()
    return None if rank else np.asarray(eeg[0]).ravel()


def main() -> int:
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        if comm.rank == 0:
            print("Run with at least two MPI ranks: mpiexec -n 2 python tests/mpi_legacy_determinism_regression.py",
                  flush=True)
        return 1

    output_dir = tempfile.mkdtemp(prefix="neurostimenv-legacy-determinism-") if comm.rank == 0 else None
    cfg = make_config(comm.bcast(output_dir, root=0))
    seed0 = int(cfg.experiment.seed)
    mpi_var = {"COMM": comm, "SIZE": comm.size, "RANK": comm.rank,
               "GLOBALSEED": seed0, "SEED": seed0 * 10000}
    caller_seeds = (mpi_var["GLOBALSEED"], mpi_var["SEED"])

    no_stim = [OFF] * N_STEPS
    with_stim = [OFF] * ONSET_STEP + [ARM, OFF, ARM, OFF]
    error = None
    try:
        a1 = run_episode(cfg, mpi_var, 1, no_stim)
        a2 = run_episode(cfg, mpi_var, 1, no_stim)   # D: fails here with 'gid already exists' if cleanup is broken
        b = run_episode(cfg, mpi_var, 1, with_stim)
    except Exception:
        error = traceback.format_exc()

    # every rank reports whether its caller seeds changed
    seeds_ok = comm.allgather((mpi_var["GLOBALSEED"], mpi_var["SEED"]) == caller_seeds)
    errors = comm.allgather(error)

    passed = False
    if comm.rank == 0:
        checks = []
        failed_ranks = [r for r, e in enumerate(errors) if e is not None]
        checks.append(("D) repeated environment creation in one process", not failed_ranks,
                       "ok" if not failed_ranks else f"exception on rank(s) {failed_ranks}:\n{errors[failed_ranks[0]]}"))
        if not failed_ranks:
            onset = len(a1) * ONSET_STEP // N_STEPS
            d_a = float(np.max(np.abs(a1 - a2)) / np.max(np.abs(a1)))
            d_b = float(np.max(np.abs(a2[:onset - 1] - b[:onset - 1])) / np.max(np.abs(a2[:onset - 1])))
            checks.append(("A) same seed, built twice", d_a < TOLERANCE, f"max rel. EEG difference = {d_a:.3e}"))
            checks.append(("B) arm vs no-stim, before onset", d_b < TOLERANCE, f"max rel. EEG difference = {d_b:.3e}"))
        checks.append(("C) caller MPI_VAR seeds unchanged", all(seeds_ok),
                       f"started at {caller_seeds}, now {(mpi_var['GLOBALSEED'], mpi_var['SEED'])} on rank 0; "
                       f"unchanged on all ranks: {all(seeds_ok)}"))
        for name, ok, detail in checks:
            print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)
        passed = all(ok for _, ok, _ in checks)
        print(f"legacy NeuronEnv determinism regression {'passed' if passed else 'FAILED'} on {comm.size} MPI rank(s).",
              flush=True)
    passed = comm.bcast(passed, root=0)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
