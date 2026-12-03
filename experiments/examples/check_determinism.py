"""
Determinism check for NeuronEnv (ballnstick, ~1 min on a laptop).

Mirrors how the experiment scripts use the env: one MPI_VAR dict, several environments
created in the same process with the same ENV_SEED.

  A) same seed, same (no) stimulation, built twice      -> EEG should be identical
  B) same seed, tACS arm vs. no stimulation              -> EEG should be identical until stimulation onset
     (up to floating-point rounding: an all-zero stimulus vs. a zero-then-pulsed one differ at ~1e-11 relative
      from t=0; tolerance 1e-9. Seed problems show up as O(1) differences.)

Usage (from experiments/examples):
  mpirun -np 2 python check_determinism.py experiment.name=det_check env=ballnstick \
      env.network.syn_activity=True experiment.tqdm=False experiment.plot=False
"""
import sys
import numpy as np
from mpi4py import MPI
from decouple import config
MAIN_PATH = config('MAIN_PATH')
sys.path.insert(1, MAIN_PATH)
import warnings
warnings.simplefilter('ignore', Warning)

import hydra
from omegaconf import DictConfig
from env.models.neuron.env import NeuronEnv
from utils.utils import prep_stim_seq

N_STEPS, ONSET_STEP = 9, 5
OFF, ARM = [0., 1.], [0.07304, 8.]


def run(cfg, MPI_VAR, seed, policy):
    COMM, RANK = MPI_VAR['COMM'], MPI_VAR['RANK']
    env = NeuronEnv(cfg, MPI_VAR, ENV_SEED=seed)          # same dict reused, as in run_mbandit.py
    win = cfg.env.simulation.obs_win_len
    env.network.tstart, env.network.tstop = 0., win * N_STEPS
    stim = prep_stim_seq(action=policy, step_size=win, steps=N_STEPS, dt=env.network.dt) if RANK == 0 else None
    i_stim, t_stim = COMM.bcast(stim, root=0)
    eeg = env.step_n(i_stim, t_stim, stim_elec=0)
    env.close()
    COMM.Barrier()
    return None if RANK else np.asarray(eeg[0]).ravel()


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    COMM = MPI.COMM_WORLD
    RANK = COMM.Get_rank()
    MPI_VAR = {'COMM': COMM, 'SIZE': COMM.Get_size(), 'RANK': RANK,
               'GLOBALSEED': cfg.experiment.seed, 'SEED': cfg.experiment.seed * 10000}
    no_stim = [OFF] * N_STEPS
    with_stim = [OFF] * ONSET_STEP + [ARM, OFF, ARM, OFF]
    a1 = run(cfg, MPI_VAR, 1, no_stim)
    a2 = run(cfg, MPI_VAR, 1, no_stim)
    b = run(cfg, MPI_VAR, 1, with_stim)
    if RANK == 0:
        onset = len(a1) * ONSET_STEP // N_STEPS
        dA = np.max(np.abs(a1 - a2)) / np.max(np.abs(a1))
        diff = np.nonzero(a2 != b)[0]
        first = diff[0] if len(diff) else len(a2)
        dt = cfg.env.network.dt
        dB = np.max(np.abs(a2[:onset - 1] - b[:onset - 1])) / np.max(np.abs(a2[:onset - 1]))
        print(f"   first differing sample: t = {first * dt:.4f} ms (stimulation onset t = {ONSET_STEP * cfg.env.simulation.obs_win_len:.1f} ms)")
        print(f"\nA) same seed, built twice           : max rel. EEG difference = {dA:.3e}  -> {'PASS' if dA < 1e-9 else 'FAIL'}")
        print(f"B) arm vs no-stim, before onset     : max rel. EEG difference = {dB:.3e}  -> {'PASS' if dB < 1e-9 else 'FAIL'}")
        print(f"   MPI_VAR['SEED'] after 3 envs     : {MPI_VAR['SEED']} (started at {cfg.experiment.seed * 10000})")


if __name__ == "__main__":
    main()
