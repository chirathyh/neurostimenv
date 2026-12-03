"""Laptop-scale four-type L23Net control of an imposed 10 Hz dipole rhythm."""

from __future__ import annotations

import argparse
from contextlib import AbstractContextManager
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from LFPy import CurrentDipoleMoment, RecExtElectrode
from mpi4py import MPI
from neuron import h
import numpy as np
from omegaconf import OmegaConf

from env.models.neuron.extracellular_online import OnlineExtracellularController
from env.models.neuron.networkenv_online import OnlineNetworkEnv
from env.models.neuron.stimulation import make_sinusoidal_electric_field
from examples.ball_and_stick.run import Bandit, ExperienceReplay
from setup.circuits.L23Net.utils import setup_network


ROOT = Path(__file__).resolve().parents[2]
TYPES = ("PYR", "PV", "SST", "VIP")
MOTIF = (("PYR", "PV"), ("PYR", "SST"), ("PV", "PYR"), ("SST", "PYR"), ("VIP", "SST"))
CONTEXTS = ("Large +", "Large −", "Small +", "Small −")
FREQUENCY_HZ = 10.0
PERIOD_MS = 1000 / FREQUENCY_HZ
OMEGA = 2 * np.pi / PERIOD_MS
DT_MS = 0.1
BURN_MS = 1000.0
PROBE_MS = 300.0
STIM_MS = 400.0
RAMP_MS = 100.0
RECOVERY_MS = 100.0
DECISION_MS = PROBE_MS + STIM_MS + RECOVERY_MS
HIGH_DOSE = 0.4
LOW_DOSE = 0.12
REFERENCE_DT_MS = 0.025
SHAM = None


@dataclass(frozen=True)
class FieldAction:
    label: str
    dose_v_per_m: float
    phase_rad: float


@dataclass(frozen=True)
class Disturbance:
    context: int
    weight_uS: float
    offset_ms: float


class LaptopNetwork(OnlineNetworkEnv):
    """Gather the same membrane currents in one NEURON call on this fixed geometry."""

    def _prepare_representative_sites(self) -> None:
        for name in self.population_names:
            population = self.populations[name]
            cell = population.cells[0]
            soma = self._section_by_label(cell, "soma")
            dendrite = self._section_by_label(cell, "apic") or self._section_by_label(cell, "dend")
            self._online_representative_sites.append({
                "population": name, "gid": int(population.gids[0]),
                "soma": soma(0.5), "dendrite": dendrite(0.5),
            })

    @staticmethod
    def _sample_representative_site(site: dict) -> dict:
        return {f"{name}_voltage_mV": float(site[name].v) for name in ("soma", "dendrite")}

    def bind_current_reader(self) -> None:
        self.current_buffer = h.Vector(len(self._online_segments))
        self.current_view = self.current_buffer.as_numpy()
        self.current_pointers = h.PtrVector(len(self._online_segments))
        for index, segment in enumerate(self._online_segments):
            self.current_pointers.pset(index, segment._ref_i_membrane_)
        self.check_current_reader()

    def check_current_reader(self) -> None:
        np.testing.assert_array_equal(
            self._read_local_membrane_currents(), super()._read_local_membrane_currents()
        )

    def _read_local_membrane_currents(self) -> np.ndarray:
        self.current_pointers.gather(self.current_buffer)
        return self.current_view

    def close_online(self) -> None:
        self.current_pointers = None
        self.current_view = None
        self.current_buffer = None
        super().close_online()


class LaptopField(OnlineExtracellularController):
    """Write the standard field to cached pointers while cell geometry is fixed."""

    def __init__(self):
        super().__init__(field_direction=(0.0, 0.0, 1.0))
        self.targets = {}

    def apply_uniform_field(self, **kwargs):
        self.targets.clear()
        return super().apply_uniform_field(**kwargs)

    def _write_segment_potentials(self, segments, values: np.ndarray) -> None:
        key = id(segments)
        if key not in self.targets:
            pointers = h.PtrVector(len(segments))
            vector = h.Vector(len(segments))
            for index, segment in enumerate(segments):
                pointers.pset(index, segment._ref_e_extracellular)
            self.targets[key] = pointers, vector, vector.as_numpy()
        pointers, vector, view = self.targets[key]
        view[:] = values
        pointers.scatter(vector)

    def clear(self, network) -> None:
        self.targets.clear()
        super().clear(network)


class FourCellCircuit(AbstractContextManager):
    """A single 34 °C L23Net episode with frozen wiring and external event timing."""

    def __init__(self, dt_ms: float, decisions: int, seed: int):
        self.dt_ms = dt_ms
        self.closed = False
        self.temp = TemporaryDirectory(prefix="neurostimenv-l23net-demo-")
        self.network = None
        try:
            self.build(decisions, seed)
        except Exception:
            self.close()
            raise

    def build(self, decisions: int, seed: int) -> None:
        comm = MPI.COMM_WORLD
        if comm.Get_size() != 1:
            raise ValueError("The four-cell laptop example runs on one MPI rank.")
        args = OmegaConf.create({"env": OmegaConf.load(ROOT / "configs/env/hl23net.yaml"),
                                 "experiment": {"debug": True, "dir": self.temp.name}})
        args.env.debug_n_neurons = {name: 1 for name in TYPES}
        args.env.network.dt = self.dt_ms
        args.env.simulation.MDD = False
        args.env.simulation.DRUG = False
        args.env.simulation.duration = BURN_MS + decisions * DECISION_MS
        self.network = LaptopNetwork(**args.env.networkParameters)
        mpi = {"COMM": comm, "SIZE": 1, "RANK": 0, "SEED": seed * 10_000, "GLOBALSEED": seed}
        setup_network(
            self.network, args, mpi,
            motif=[(f"HL23{pre}", f"HL23{post}") for pre, post in MOTIF],
            background=False, legacy_stimuli=False,
        )
        self.cells = {name: self.network.populations[f"HL23{name}"].cells[0] for name in TYPES}
        pyr = self.cells["PYR"]
        soma_idx = int(pyr.get_idx(section="soma")[0])
        soma_um = np.array([axis[soma_idx].mean() for axis in (pyr.x, pyr.y, pyr.z)])
        self.electrode_um = soma_um + np.array([120.0, 0.0, 50.0])
        probe = RecExtElectrode(cell=None, x=self.electrode_um[0:1], y=self.electrode_um[1:2],
                                z=self.electrode_um[2:3], sigma=0.3, method="pointsource")
        apical = [sec for sec in pyr.allseclist if ".apic[" in sec.name()]
        self.synapse = h.Exp2Syn(max(apical, key=lambda sec: sec.L)(0.5))
        self.synapse.e = 0.0
        self.synapse.tau1 = 0.3
        self.synapse.tau2 = 3.0
        self.input_connection = h.NetCon(None, self.synapse)
        self.field = LaptopField()
        self.field.prepare_network(self.network)
        self.network.initialize_online(
            probes={"current_dipole_moment": CurrentDipoleMoment(cell=None), "virtual_electrode": probe},
            comm=comm, max_step_ms=10.0, temperature_mode="configured",
            record_representative_state=True, representative_state_interval_ms=1.0,
        )
        self.network.bind_current_reader()
        self.advance(BURN_MS)
        self.network.check_current_reader()

    def __exit__(self, *exc_info):
        self.close()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.network is not None:
            if hasattr(self, "field"):
                self.field.clear(self.network)
            self.input_connection = None
            self.synapse = None
            self.network.close_online()
            self.network.pc.gid_clear()
            for cell in getattr(self, "cells", {}).values():
                cell.strip_hoc_objects()
            self.cells = {}
            self.network = None
            h("forall delete_section()")
        self.temp.cleanup()

    def enqueue(self, disturbance: Disturbance) -> np.ndarray:
        start = self.network.canonical_time_ms
        events = start + disturbance.offset_ms + PERIOD_MS * np.arange(round(DECISION_MS / PERIOD_MS))
        if events[0] <= start or events[-1] >= start + DECISION_MS:
            raise ValueError("Afferent events must lie strictly inside a decision.")
        self.input_connection.weight[0] = disturbance.weight_uS
        for event in events:
            self.input_connection.event(float(event))
        return events

    def advance(self, duration_ms: float, action: FieldAction | None = SHAM) -> dict:
        start = self.network.canonical_time_ms
        if action is None:
            result = self.network.advance_online(stop_ms=start + duration_ms)
            result["field_at_samples"] = np.zeros(result["sample_count"])
        else:
            wave = make_sinusoidal_electric_field(
                amplitude_v_per_m=action.dose_v_per_m, frequency_hz=FREQUENCY_HZ,
                phase_rad=(action.phase_rad + OMEGA * start) % (2 * np.pi),
                dt_ms=self.dt_ms, start_ms=start, duration_ms=duration_ms, ramp_ms=RAMP_MS,
            )
            applied = self.field.apply_uniform_field(
                network=self.network, field_v_per_m=wave.field_v_per_m, time_ms=wave.time_ms,
            )
            result = self.network.advance_online(stop_ms=applied.stop_ms, before_advance=self.field.set_time)
            self.field.clear(self.network)
            if self.field.max_abs_extracellular(self.network) != 0.0:
                raise RuntimeError("The online field did not clear at the end of the block.")
            result["field_at_samples"] = wave.field_v_per_m[:-1]
        result["depth_dipole"] = result["probe_data_by_name"]["current_dipole_moment"][2]
        result["electrode_uV"] = result["probe_data_by_name"]["virtual_electrode"][0] * 1000
        if (not np.isfinite(result["depth_dipole"]).all() or
                not np.isfinite(result["electrode_uV"]).all() or h.celsius != 34.0):
            raise RuntimeError("The four-cell run produced invalid dipole data or temperature.")
        return result

    def trial(self, disturbance: Disturbance | None, action: FieldAction | None) -> dict:
        events = self.enqueue(disturbance) if disturbance is not None else np.empty(0)
        probe = self.advance(PROBE_MS)
        plateau = self.advance(STIM_MS, action)
        recovery = self.advance(RECOVERY_MS)
        return {"probe": probe, "active": plateau, "recovery": recovery, "events": events}


def phasor(window: dict, left_ms: float, right_ms: float) -> complex:
    time = window["sample_times_ms"]
    relative = time - window["t_start_ms"]
    mask = (relative > left_ms + 1e-8) & (relative <= right_ms + 1e-8)
    phase = OMEGA * time[mask]
    design = np.column_stack((np.ones(np.count_nonzero(mask)), np.sin(phase), np.cos(phase)))
    _, sine, cosine = np.linalg.lstsq(design, window["depth_dipole"][mask], rcond=None)[0]
    return complex(sine, cosine)


def before_field(window: dict) -> complex:
    return phasor(window, 100.0, PROBE_MS)


def during_field(window: dict) -> complex:
    return phasor(window, RAMP_MS, STIM_MS - RAMP_MS)


def spike_counts(trial: dict) -> list[int]:
    return [sum(len(trial[stage]["spikes"][f"HL23{name}"]["times_ms"])
                for stage in ("probe", "active", "recovery")) for name in TYPES]


def one_trial(dt_ms: float, seed: int, disturbance: Disturbance | None, action: FieldAction | None) -> dict:
    with FourCellCircuit(dt_ms, 1, seed) as circuit:
        result = circuit.trial(disturbance, action)
        circuit.network.check_current_reader()
        return result


def calibration(dt_ms: float, seed: int) -> tuple[float, float, tuple, np.ndarray, np.ndarray]:
    """Balance the synthetic disturbance with the measured circuit field response."""
    high_only = one_trial(dt_ms, seed, None, FieldAction("High calibration", HIGH_DOSE, 0.0))
    low_only = one_trial(dt_ms, seed, None, FieldAction("Low calibration", LOW_DOSE, 0.0))
    high, low = [during_field(row["active"]) for row in (high_only, low_only)]
    test_weight = 0.0001
    afferent_only = one_trial(dt_ms, seed, Disturbance(0, test_weight, 12.5), SHAM)
    incoming = during_field(afferent_only["active"])
    if min(abs(high), abs(low), abs(incoming)) <= 1e-6:
        raise RuntimeError("The pilot needs a measurable dipole response to field and afferent drive.")
    weight = test_weight * abs(high) / abs(incoming)
    phase = float((np.angle(incoming) + np.pi - np.angle(high)) % (2 * np.pi))
    actions = (SHAM, FieldAction("High A", HIGH_DOSE, phase), FieldAction("High B", HIGH_DOSE, phase + np.pi),
               FieldAction("Low A", LOW_DOSE, phase), FieldAction("Low B", LOW_DOSE, phase + np.pi))
    responses = np.array([0j, *(response * np.exp(1j * action.phase_rad)
                               for response, action in zip((high, high, low, low), actions[1:]))])
    scale = abs(high)
    nominal = [Disturbance(i, weight * (1.0 if i < 2 else LOW_DOSE / HIGH_DOSE),
                           12.5 + 50.0 * (i % 2)) for i in range(4)]
    rows = np.empty((len(nominal), len(actions)))
    for i, drive in enumerate(nominal):
        for j, action in enumerate(actions):
            trial = one_trial(dt_ms, seed, drive, action)
            rows[i, j] = abs(during_field(trial["active"]))
            if any(spike_counts(trial)):
                raise RuntimeError("The controlled pilot left the intended subthreshold regime.")
        print(f"{CONTEXTS[i]} residual dipole (nA·µm): {rows[i].round(4)}", flush=True)
    return weight, scale, actions, responses, rows


def reference_check(seed: int, weight: float, actions: tuple, nominal_rows: np.ndarray) -> list[dict]:
    """Compare sham and the frozen dose at both phases on the fine time grid."""
    checks = []
    for context, opposing in ((0, 1), (2, 3)):
        drive = Disturbance(context, weight * (1 if context == 0 else LOW_DOSE / HIGH_DOSE), 12.5)
        indices = [0, opposing, opposing + 1]
        fine = np.array([abs(during_field(one_trial(REFERENCE_DT_MS, seed, drive, actions[i])["active"]))
                         for i in indices])
        coarse = nominal_rows[context, indices]
        checks.append({
            "context": CONTEXTS[context], "action_indices": indices,
            "reference_dt_ms": REFERENCE_DT_MS,
            "reference_residual_nA_um": fine.tolist(),
            "demo_residual_nA_um": coarse.tolist(),
            "passed": bool(fine[1] < fine[0] < fine[2] and
                           np.max(np.abs(fine - coarse)) < 0.10 * fine[0]),
        })
    return checks


def schedule(weight: float, count: int, seed: int, *, held_out: bool) -> list[Disturbance]:
    rng = np.random.default_rng(seed)
    contexts = np.concatenate([rng.permutation(4) for _ in range(count // 4)])
    if held_out:
        contexts[:4] = np.arange(4)
    return [Disturbance(
        int(context), weight * rng.uniform(0.94, 1.06) * (1.0 if context < 2 else LOW_DOSE / HIGH_DOSE),
        12.5 + 50.0 * (context % 2) + rng.uniform(-1.5, 1.5),
    ) for context in contexts]


def morphology(circuit: FourCellCircuit) -> dict[str, np.ndarray]:
    """Export the loaded and oriented hoc geometry, preserving branch identity."""
    geometry = {"virtual_electrode_um": circuit.electrode_um}
    for name, cell in circuit.cells.items():
        paths, types = [], []
        soma = circuit.network._section_by_label(cell, "soma")
        for section in cell.allseclist:
            points = np.array([[h.x3d(i, sec=section), h.y3d(i, sec=section), h.z3d(i, sec=section)]
                               for i in range(int(h.n3d(sec=section)))])
            if points.shape[0] < 2:
                continue
            kind = section.name().rsplit(".", 1)[-1].split("[", 1)[0]
            if section == soma:
                geometry[f"{name}_soma_um"] = points.mean(axis=0)
            segments = np.stack((points[:-1], points[1:]), axis=1)
            paths.append(segments)
            types.extend([kind] * len(segments))
        geometry[f"{name}_segments_um"] = np.concatenate(paths, axis=0)
        geometry[f"{name}_branch"] = np.array(types, dtype="U12")
    return geometry


def trace_row(trial: dict, dt_ms: float) -> dict[str, np.ndarray]:
    stride = round(1 / dt_ms)
    stage_rows = []
    for stage in ("probe", "active", "recovery"):
        window = trial[stage]
        soma, dendrite = [], []
        for name in TYPES:
            site = next(v for k, v in window["representative_state"].items() if k.startswith(f"HL23{name}_"))
            soma.append(site["soma_voltage_mV"])
            dendrite.append(site["dendrite_voltage_mV"])
        stage_rows.append({
            "time_ms": window["sample_times_ms"][stride - 1::stride],
            "dipole_nA_um": window["depth_dipole"][stride - 1::stride],
            "electrode_uV": window["electrode_uV"][stride - 1::stride],
            "field_v_per_m": window["field_at_samples"][stride - 1::stride],
            "soma_mV": np.column_stack(soma), "dendrite_mV": np.column_stack(dendrite),
        })
    return {key: np.concatenate([stage[key] for stage in stage_rows]) for key in stage_rows[0]}


def run_episode(
    policy: str, drives: list[Disturbance], actions: tuple, responses: np.ndarray,
    scale: float, model: Bandit, dt_ms: float, build_seed: int, policy_seed: int,
) -> tuple[list[dict], dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(policy_seed)
    trainer = ExperienceReplay(len(actions), policy_seed + 1)
    records, traces = [], {}
    replay_indices = set(range(4))
    if policy == "train":
        replay_indices.update(range(len(drives) - 4, len(drives)))
    with FourCellCircuit(dt_ms, len(drives), build_seed) as circuit:
        geometry = morphology(circuit) if policy == "train" else {}
        for index, drive in enumerate(drives):
            start = circuit.network.canonical_time_ms
            events = circuit.enqueue(drive)
            observation = circuit.advance(PROBE_MS)
            obs = before_field(observation)
            features = np.array([obs.real, obs.imag]) / scale
            predictions, hidden = model.predict(features)
            exploring = False
            if policy == "train":
                epsilon = max(0.18, 0.85 - 0.95 * index / len(drives))
                exploring = rng.random() < epsilon
                action = int(rng.integers(len(actions))) if exploring else int(np.argmax(predictions))
            elif policy == "learned":
                action = int(np.argmax(predictions))
            elif policy == "calibrated":
                action = int(np.argmin(np.abs(obs + responses)))
            elif policy == "sham":
                action = 0
            else:
                raise ValueError(f"Unknown policy {policy!r}.")
            record = index in replay_indices and policy != "calibrated"
            before = model.snapshot() if record else None
            active = circuit.advance(STIM_MS, actions[action])
            residual = abs(during_field(active))
            reward = float(features @ features - (residual / scale) ** 2)
            if policy == "train":
                trainer.learn(model, features, action, reward)
            recovery = circuit.advance(RECOVERY_MS)
            trial = {"probe": observation, "active": active, "recovery": recovery}
            row = {
                "index": index, "started_ms": start, "context": drive.context,
                "afferent_weight_uS": drive.weight_uS, "afferent_offset_ms": drive.offset_ms,
                "probe_nA_um": abs(obs), "residual_nA_um": residual,
                "observation": features.tolist(), "action": action,
                "exploration": exploring, "reward": reward, "predicted_rewards": predictions.tolist(),
                "hidden_activation": hidden.tolist(), "spike_counts": spike_counts(trial),
            }
            records.append(row)
            if record:
                trace = f"{policy}_{index:03d}"
                for key, values in trace_row(trial, dt_ms).items():
                    traces[f"{trace}_{key}"] = values
                traces[f"{trace}_afferent_ms"] = events
                row.update(trace=trace, weights_before=before, weights_after=model.snapshot())
            if (index + 1) % 24 == 0 or index + 1 == len(drives):
                print(f"{policy} {index + 1}/{len(drives)} decisions", flush=True)
        circuit.network.check_current_reader()
    return records, traces, geometry


def report(rows: list[dict]) -> dict:
    residual = np.array([row["residual_nA_um"] for row in rows])
    context = np.array([row["context"] for row in rows])
    action = np.array([row["action"] for row in rows])
    return {
        "mean_residual_nA_um": float(np.mean(residual)),
        "spike_counts": dict(zip(TYPES, np.sum([row["spike_counts"] for row in rows], axis=0).tolist())),
        "by_context": {
            label: {"mean_residual_nA_um": float(np.mean(residual[context == i])),
                    "action_counts": np.bincount(action[context == i], minlength=5).tolist()}
            for i, label in enumerate(CONTEXTS)
        },
    }


def run(output: Path, dt_ms: float, seed: int, train_count: int, test_count: int) -> dict:
    start = perf_counter()
    weight, scale, actions, responses, rows = calibration(dt_ms, seed)
    expected = [1, 2, 3, 4]
    if not np.array_equal(np.argmin(rows, axis=1), expected) or np.any(np.min(rows, axis=1) > 0.3 * rows[:, 0]):
        raise RuntimeError("The sham/active pilot did not demonstrate the required dose and phase ordering.")
    convergence = reference_check(seed, weight, actions, rows)
    if not all(check["passed"] for check in convergence):
        raise RuntimeError(f"The chosen time step did not reproduce the fine-grid action contrast: {convergence}")
    print("Coarse and fine time grids agree on the paired action contrasts.", flush=True)
    training_drive = schedule(weight, train_count, seed + 21, held_out=False)
    held_out_seed = seed + 10_001
    held_out_drive = schedule(weight, test_count, held_out_seed, held_out=True)
    model = Bandit(seed + 2, n_actions=len(actions))
    training, traces, geometry = run_episode("train", training_drive, actions, responses,
                                            scale, model, dt_ms, seed, seed + 3)
    frozen = model.snapshot()
    evaluation = {}
    for policy in ("learned", "sham", "calibrated"):
        results, replay, _ = run_episode(policy, held_out_drive, actions, responses,
                                         scale, model, dt_ms, seed, seed + 4)
        evaluation[policy] = results
        traces.update(replay)
    if frozen != model.snapshot():
        raise RuntimeError("The held-out controller changed weights.")
    metrics = {policy: report(values) for policy, values in evaluation.items()}
    sham = metrics["sham"]["mean_residual_nA_um"]
    learned = metrics["learned"]["mean_residual_nA_um"]
    agree = sum(a["action"] == b["action"] for a, b in zip(evaluation["learned"], evaluation["calibrated"]))
    result = {
        "protocol": {"dt_ms": dt_ms, "temperature_c": 34.0, "frequency_hz": FREQUENCY_HZ,
                     "probe_ms": PROBE_MS, "action_ms": STIM_MS, "ramp_ms": RAMP_MS,
                     "recovery_ms": RECOVERY_MS, "burn_in_ms": BURN_MS, "replay_interval_ms": 1.0},
        "circuit": {"types": list(TYPES), "motif": MOTIF, "background_noise": False,
                    "mdd": False, "afferent_target": "PYR apical dendrite", "structural_seed": seed,
                    "virtual_electrode": {"xyz_um": geometry["virtual_electrode_um"].tolist(),
                                          "conductivity_s_per_m": 0.3, "method": "pointsource"}},
        "contexts": list(CONTEXTS), "held_out_seed": held_out_seed,
        "action_labels": [a.label if a else "Sham" for a in actions],
        "doses_v_per_m": [a.dose_v_per_m if a else 0.0 for a in actions],
        "phases_rad": [a.phase_rad if a else None for a in actions],
        "field_response_scale_nA_um": scale, "nominal_large_input_uS": weight,
        "nominal_action_map_nA_um": rows.tolist(), "time_step_checks": convergence,
        "training_count": train_count, "held_out_count": test_count,
        "training": training, "evaluation": evaluation, "learned_weights": frozen,
        "metrics": metrics, "calibrated_action_agreement": agree,
        "reduction_vs_sham_percent": 100 * (1.0 - learned / sham),
        "wall_seconds": perf_counter() - start,
    }
    np.savez_compressed(output / "replay_traces.npz", **geometry, **traces)
    (output / "experiment.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dt-ms", type=float, default=DT_MS)
    parser.add_argument("--seed", type=int, default=61)
    parser.add_argument("--output", type=Path, default=ROOT / "results/l23net_four_cell_control_demo")
    parser.add_argument("--train", type=int, default=120)
    parser.add_argument("--held-out", type=int, default=16)
    parser.add_argument("--pilot-only", action="store_true")
    options = parser.parse_args()
    if (not np.isfinite(options.dt_ms) or options.dt_ms <= 0
            or not np.isclose(round(1 / options.dt_ms) * options.dt_ms, 1.0)):
        parser.error("The integration time step must divide the 1 ms display interval.")
    if options.train < 8 or options.held_out < 4 or options.train % 4 or options.held_out % 4:
        parser.error("Use balanced multiples of four with at least eight training and four held-out decisions.")
    if options.pilot_only:
        start = perf_counter()
        weight, scale, _, _, rows = calibration(options.dt_ms, options.seed)
        print(f"Field response {scale:.6g} nA·µm, calibrated synapse weight {weight:.6g} µS.")
        print(f"Best nominal actions {np.argmin(rows, axis=1).tolist()} in {perf_counter() - start:.1f} s.", flush=True)
        return
    options.output.mkdir(parents=True, exist_ok=False)
    result = run(options.output, options.dt_ms, options.seed, options.train, options.held_out)
    print(json.dumps({k: result[k] for k in ("metrics", "reduction_vs_sham_percent",
                                            "calibrated_action_agreement", "wall_seconds")}, indent=2))
    print(f"Saved four-cell control demo to {options.output.resolve()}.", flush=True)


if __name__ == "__main__":
    main()
