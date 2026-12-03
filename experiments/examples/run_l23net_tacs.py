"""Run three short L23Net windows with an online tACS action."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from hydra import compose, initialize_config_dir
from mpi4py import MPI
import numpy as np

from env.models.neuron.env_online import OnlineNeuronEnv


def example_config(output_dir: str, parameterization: str):
    config_dir = Path(__file__).resolve().parents[2] / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(
            config_name="config",
            overrides=[
                "env=hl23net",
                "experiment.debug=true",
                "experiment.tqdm=false",
                "env.debug_n_neurons.PYR=1",
                "env.debug_n_neurons.PV=1",
                "env.debug_n_neurons.SST=1",
                "env.debug_n_neurons.VIP=1",
                "env.network.dt=0.125",
                "env.simulation.duration=300",
                "env.simulation.obs_win_len=100",
                "env.ts.apply=true",
                f"env.online.stimulation.parameterization={parameterization}",
            ],
        )
    cfg.experiment.dir = output_dir
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parameterization",
        choices=("uniform_field", "point_source_current"),
        default="uniform_field",
        help="Use peak tissue field in V/m, or point-source current in mA.",
    )
    mode = parser.parse_args().parameterization
    comm = MPI.COMM_WORLD

    with ExitStack() as resources:
        output_dir = None
        if comm.rank == 0:
            output_dir = resources.enter_context(
                TemporaryDirectory(prefix="neurostimenv-l23net-")
            )
        cfg = example_config(comm.bcast(output_dir, root=0), mode)
        seed = int(cfg.experiment.seed)
        environment = OnlineNeuronEnv(
            cfg,
            {
                "COMM": comm,
                "SIZE": comm.size,
                "RANK": comm.rank,
                "GLOBALSEED": seed,
                "SEED": seed * 10_000,
            },
        )
        resources.callback(environment.close)
        read_voltage = environment.stimulation_controller.max_abs_extracellular

        baseline = environment.step_online(None)
        phase_rad = np.pi / 4
        if mode == "uniform_field":
            action = {"ac_amplitude_v_per_m": 0.2, "montage": "cortical_depth"}
            waveform_key, waveform_amplitude = "field_v_per_m", 0.2
        else:
            action = {"amplitude_mA": 2e-6}
            waveform_key, waveform_amplitude = "current_nA", 2.0
        active = environment.step_online(
            {**action, "frequency_hz": 10.0, "phase_rad": phase_rad}
            if comm.rank == 0 else None
        )
        active_voltage = read_voltage(environment.network)
        recovery = environment.step_online(None)
        recovery_voltage = read_voltage(environment.network)
        diagnostics = environment.network.online_diagnostics()
        rank_checks = comm.gather(
            (
                diagnostics["local_cell_count"],
                diagnostics["canonical_time_ms"],
                diagnostics["effective_h_celsius"],
                active_voltage,
                recovery_voltage,
            ),
            root=0,
        )

        if comm.rank == 0:
            dt = float(cfg.env.network.dt)
            samples = round(float(cfg.env.simulation.obs_win_len) / dt)
            for index, window in enumerate((baseline, active, recovery)):
                times = (index * samples + np.arange(1, samples + 1)) * dt
                np.testing.assert_array_equal(window["time_ms"], times)
                eeg = np.asarray(window["eeg_v"])
                if eeg.shape != (1, samples) or not np.all(np.isfinite(eeg)):
                    raise RuntimeError("The example did not return a complete finite EEG window.")

            stimulation = active["stimulation"]
            time_seconds = (stimulation["time_ms"] - 100.0) / 1000.0
            np.testing.assert_allclose(
                stimulation[waveform_key],
                waveform_amplitude * np.sin(2 * np.pi * 10.0 * time_seconds + phase_rad),
                atol=1e-12,
                rtol=0.0,
            )
            np.testing.assert_array_equal(recovery["stimulation"][waveform_key], 0.0)
            if sum(row[0] for row in rank_checks) != 4 or not recovery["done"]:
                raise RuntimeError("The four-cell example did not complete its episode.")
            for cells, time_ms, celsius, on_voltage, off_voltage in rank_checks:
                if (
                    time_ms != 300.0
                    or celsius != float(cfg.env.network.celsius)
                    or (cells and not on_voltage > 0.0)
                    or off_voltage != 0.0
                ):
                    raise RuntimeError("A rank failed the timing, temperature or field readback check.")
            print(
                f"{mode} passed on {comm.size} MPI rank(s). "
                f"Three windows of {samples} finite EEG samples and zero field after removal.",
                flush=True,
            )


if __name__ == "__main__":
    main()
