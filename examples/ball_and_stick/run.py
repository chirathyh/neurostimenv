"""Learn online to reduce an imposed 10 Hz membrane-voltage oscillation."""

from __future__ import annotations

import argparse
from contextlib import AbstractContextManager
from copy import deepcopy
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from LFPy import NetworkCell
from neuron import h

from env.models.neuron.extracellular_online import OnlineExtracellularController
from env.models.neuron.stimulation import make_sinusoidal_electric_field


ROOT = Path(__file__).resolve().parents[2]
DT_MS = 0.0625
TEMPERATURE_C = 6.3
FREQUENCY_HZ = 10.0
OMEGA_PER_MS = 2 * np.pi * FREQUENCY_HZ / 1000
FIELD_V_PER_M = 0.4
WEAK_DRIVE_FRACTION = 0.28
LOW_FIELD_V_PER_M = FIELD_V_PER_M * WEAK_DRIVE_FRACTION
PROBE_MS = 300.0
STIM_MS = 400.0
RAMP_MS = 100.0
RECOVERY_MS = 100.0
BURN_MS = 300.0
REPLAY_DT_MS = 1.0
CONTEXT_LABELS = ("Large +", "Large −", "Small +", "Small −")


@dataclass(frozen=True)
class Disturbance:
    """Simulator input, kept outside the policy's observation."""

    context: int
    current_nA: float
    phase_rad: float


@dataclass
class Window:
    time_ms: np.ndarray
    soma_mV: np.ndarray
    replay: dict[str, np.ndarray]


class OneCellEnv(AbstractContextManager):
    """Advance the same fixed-step NEURON cell across all decisions."""

    def __init__(self, duration_ms: float):
        morphology = ROOT / "setup/circuits/ballnstick"
        self.cell = NetworkCell(
            morphology=str(morphology / "BallAndStick.hoc"),
            templatefile=str(morphology / "BallAndStickTemplate.hoc"),
            templatename="BallAndStickTemplate",
            templateargs=None,
            delete_sections=False,
            dt=DT_MS,
            tstop=duration_ms,
            verbose=False,
        )
        self.sections = tuple(self.cell.allseclist)
        self.segments = [segment for section in self.sections for segment in section]
        soma_section = next(sec for sec in self.sections if "soma" in sec.name())
        self.soma_index = next(
            i for i, segment in enumerate(self.segments) if segment.sec == soma_section
        )
        self.soma = self.segments[self.soma_index]
        self.geometry = {
            "z_endpoints_um": np.asarray(self.cell.z).copy(),
            "diameter_um": np.asarray(self.cell.d).copy(),
            "soma_index": self.soma_index,
        }
        self.network = SimpleNamespace(
            populations={"cell": SimpleNamespace(cells=[self.cell])},
            population_names=("cell",),
            canonical_time_ms=0.0,
            dt=DT_MS,
        )
        self.field = OnlineExtracellularController(field_direction=(0.0, 0.0, 1.0))
        self.field.prepare_network(self.network)
        self.current = h.IClamp(self.soma)
        self.current.delay = 0
        self.current.dur = duration_ms + DT_MS
        self.current.amp = 0
        self.steps = 0
        self.duration_ms = duration_ms
        self.closed = False
        h.CVode().active(0)
        h.dt = DT_MS
        h.celsius = TEMPERATURE_C
        h.finitialize(-65.0)
        self.step_online(None, BURN_MS)
        self.rest_mV = np.array([segment.v for segment in self.segments])

    def __exit__(self, *exc_info):
        self.close()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.field.clear(self.network)
        self.current = None
        self.soma = None
        self.segments.clear()
        self.cell.strip_hoc_objects()
        self.sections = ()

    def step_online(
        self,
        phase_rad: float | None,
        duration_ms: float,
        disturbance: Disturbance | None = None,
        *,
        amplitude_v_per_m: float = FIELD_V_PER_M,
        replay: bool = False,
    ) -> Window:
        """Apply one zero-ended field window and observe transmembrane voltage."""
        count = round(duration_ms / DT_MS)
        start = self.steps * DT_MS
        stop = (self.steps + count) * DT_MS
        stride = round(REPLAY_DT_MS / DT_MS)
        if (
            self.closed or count <= 0 or count % stride
            or count * DT_MS != duration_ms or stop > self.duration_ms
            or float(h.t) != start
        ):
            raise ValueError("The window must fit the live simulation and fixed recording grid.")

        field_values = np.zeros(count + 1)
        if phase_rad is not None:
            waveform = make_sinusoidal_electric_field(
                amplitude_v_per_m=amplitude_v_per_m,
                frequency_hz=FREQUENCY_HZ,
                phase_rad=(phase_rad + OMEGA_PER_MS * start) % (2 * np.pi),
                dt_ms=DT_MS,
                start_ms=start,
                duration_ms=duration_ms,
                ramp_ms=RAMP_MS,
            )
            field_values = waveform.field_v_per_m
            if field_values[0] != 0.0 or field_values[-1] != 0.0:
                raise RuntimeError("The field must be zero before and after each action.")
            self.field.apply_uniform_field(
                network=self.network,
                field_v_per_m=field_values,
                time_ms=waveform.time_ms,
            )
        else:
            self.field.clear(self.network)

        left_time = start + np.arange(count) * DT_MS
        drive = np.zeros(count) if disturbance is None else (
            disturbance.current_nA * np.sin(OMEGA_PER_MS * left_time + disturbance.phase_rad)
        )
        soma = np.empty(count)
        profile = np.empty((count // stride, len(self.segments))) if replay else None
        advance = h.fadvance
        set_field_time = self.field.set_time
        current, soma_segment = self.current, self.soma
        for index, (time, drive_value) in enumerate(zip(left_time, drive)):
            current.amp = drive_value
            if phase_rad is not None:
                set_field_time(time)
            advance()
            soma[index] = soma_segment.v
            if profile is not None and (index + 1) % stride == 0:
                profile[index // stride] = [segment.v for segment in self.segments]

        self.steps += count
        self.network.canonical_time_ms = stop
        if phase_rad is not None:
            self.field.set_time(stop)
        if (
            float(h.t) != stop
            or self.field.max_abs_extracellular(self.network) != 0.0
            or not np.isfinite(soma).all()
            or np.max(soma) > -20.0
        ):
            raise RuntimeError("Failed fixed-step, field-removal, or subthreshold check.")
        time_ms = left_time + DT_MS
        samples = slice(stride - 1, None, stride)
        recorded = {} if profile is None else {
            "time_ms": time_ms[samples],
            "field_v_per_m": field_values[:-1][samples],
            "drive_nA": drive[samples],
            "membrane_mV": profile,
        }
        return Window(time_ms, soma, recorded)


def phasor(window: Window, skip_ms: float, tail_ms: float = 0.0) -> complex:
    """Fit a bias, sine and cosine to an integer number of known cycles."""
    left = round(skip_ms / DT_MS)
    right = len(window.soma_mV) - round(tail_ms / DT_MS)
    t = window.time_ms[left:right]
    phase = OMEGA_PER_MS * t
    design = np.column_stack((np.ones(len(t)), np.sin(phase), np.cos(phase)))
    _, in_phase, quadrature = np.linalg.lstsq(
        design, window.soma_mV[left:right], rcond=None
    )[0]
    return complex(in_phase, quadrature)


@dataclass(frozen=True)
class FieldAction:
    label: str
    amplitude_v_per_m: float
    phase_rad: float | None
    soma_response_mV: complex


@dataclass(frozen=True)
class Calibration:
    field_response_mV: complex
    current_nA: float
    actions: tuple[FieldAction, ...]
    residuals_uV: np.ndarray

    @property
    def scale_mV(self) -> float:
        return abs(self.field_response_mV)

    @property
    def best_fixed_active(self) -> int:
        return int(np.argmin(np.mean(self.residuals_uV[:, 1:] ** 2, axis=0))) + 1

    @property
    def action_labels(self) -> list[str]:
        return [action.label for action in self.actions]

    def disturbance(
        self, context: int, gain: float = 1.0, phase_offset: float = 0.0
    ) -> Disturbance:
        current = self.current_nA * (1.0 if context < 2 else WEAK_DRIVE_FRACTION) * gain
        return Disturbance(context, current, context % 2 * np.pi + phase_offset)


def calibrate(*, two_dose: bool = False) -> Calibration:
    probe_current = 0.002
    with OneCellEnv(BURN_MS + 2 * STIM_MS + RECOVERY_MS) as cell:
        field_only = phasor(cell.step_online(0.0, STIM_MS), RAMP_MS, RAMP_MS)
        cell.step_online(None, RECOVERY_MS)
        clamp_only = phasor(
            cell.step_online(None, STIM_MS, Disturbance(0, probe_current, 0.0)),
            RAMP_MS,
            RAMP_MS,
        )
    if min(abs(field_only), abs(clamp_only)) < 0.001:
        raise RuntimeError("The calibration requires measurable fields and clamp responses.")
    current_nA = probe_current * abs(field_only) / abs(clamp_only)
    opposing_phase = (np.angle(clamp_only) + np.pi - np.angle(field_only)) % (2 * np.pi)
    phases = (float(opposing_phase), float((opposing_phase + np.pi) % (2 * np.pi)))
    dose_responses = [("High" if two_dose else "Phase", FIELD_V_PER_M, field_only)]
    if two_dose:
        with OneCellEnv(BURN_MS + STIM_MS) as cell:
            weak_window = cell.step_online(0.0, STIM_MS, amplitude_v_per_m=LOW_FIELD_V_PER_M)
            weak_field_only = phasor(weak_window, RAMP_MS, RAMP_MS)
        dose_responses.append(("Low", LOW_FIELD_V_PER_M, weak_field_only))

    actions = (FieldAction("Sham", 0.0, None, 0j), *(
        FieldAction(f"{dose} {letter}", amplitude, phase, response * np.exp(1j * phase))
        for dose, amplitude, response in dose_responses
        for letter, phase in zip(("A", "B"), phases)
    ))
    residuals = np.empty((len(CONTEXT_LABELS), len(actions)))
    calibration = Calibration(field_only, current_nA, actions, residuals)

    # This action map verifies controllability. The MLP learns from rewards
    # obtained in its own episode, with no access to this map or context labels.
    for context in range(len(CONTEXT_LABELS)):
        for index, action in enumerate(actions):
            drive = calibration.disturbance(context)
            with OneCellEnv(BURN_MS + PROBE_MS + STIM_MS) as cell:
                cell.step_online(None, PROBE_MS, drive)
                window = cell.step_online(action.phase_rad, STIM_MS, drive,
                                          amplitude_v_per_m=action.amplitude_v_per_m)
                residuals[context, index] = 1000 * abs(phasor(window, RAMP_MS, RAMP_MS))
    winners = np.argmin(residuals, axis=1)
    expected = [1, 2, 3, 4] if two_dose else [1, 2, 0, 0]
    controllable = 4 if two_dose else 2
    if (
        not np.array_equal(winners, expected)
        or np.any(np.min(residuals[:controllable], axis=1) > 0.25 * residuals[:controllable, 0])
    ):
        raise RuntimeError(f"The pilot did not reproduce the expected dose and phase choices: {residuals}.")
    return calibration


class Bandit:
    """A NumPy MLP fitted online on the selected action's observed reward."""

    def __init__(self, seed: int, learning_rate: float = 0.045, *, n_actions: int = 3):
        rng = np.random.default_rng(seed)
        self.input_weights = rng.normal(0, 0.25, (2, 8))
        self.hidden_bias = np.zeros(8)
        # Equal initial action values give the learner no preferred phase.
        self.output_weights = np.zeros((8, n_actions))
        self.output_bias = np.zeros(n_actions)
        self.learning_rate = learning_rate

    def predict(self, observation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden = np.tanh(observation @ self.input_weights + self.hidden_bias)
        return hidden @ self.output_weights + self.output_bias, hidden

    def update(self, observation: np.ndarray, action: int, reward: float) -> None:
        predicted, hidden = self.predict(observation)
        error = predicted[action] - reward
        hidden_error = error * self.output_weights[:, action] * (1 - hidden ** 2)
        rate = self.learning_rate
        self.output_weights[:, action] -= rate * error * hidden
        self.output_bias[action] -= rate * error
        self.input_weights -= rate * np.outer(observation, hidden_error)
        self.hidden_bias -= rate * hidden_error

    def snapshot(self) -> dict:
        return {
            name: getattr(self, name).tolist()
            for name in ("input_weights", "hidden_bias", "output_weights", "output_bias")
        }


class ExperienceReplay:
    """Revisit one measured outcome from each previously tried action."""

    def __init__(self, n_actions: int, seed: int):
        self.rng = np.random.default_rng(seed)
        self.by_action: list[list[tuple[np.ndarray, float]]] = [[] for _ in range(n_actions)]

    def learn(self, model: Bandit, observation: np.ndarray, action: int, reward: float) -> None:
        model.update(observation, action, reward)
        self.by_action[action].append((observation, reward))
        for arm, records in enumerate(self.by_action):
            if records:
                past_observation, past_reward = records[self.rng.integers(len(records))]
                model.update(past_observation, arm, past_reward)


def schedule(calibration: Calibration, count: int, seed: int, held_out: bool) -> list:
    rng = np.random.default_rng(seed)
    contexts = np.concatenate([rng.permutation(4) for _ in range(count // 4)])
    if held_out:
        contexts[:4] = np.arange(4)
    return [
        calibration.disturbance(int(context), rng.uniform(0.92, 1.08), rng.uniform(-0.15, 0.15))
        for context in contexts
    ]


def run_episode(
    policy: str,
    disturbances: list[Disturbance],
    calibration: Calibration,
    model: Bandit,
    seed: int,
    replay_indices: set[int],
    *,
    checkpoints: dict[int, Bandit | None] | None = None,
) -> tuple[list[dict], dict[str, np.ndarray], dict]:
    rng = np.random.default_rng(seed)
    stats = []
    traces = {}
    trial_ms = PROBE_MS + STIM_MS + RECOVERY_MS
    cap = calibration.scale_mV
    n_actions = len(calibration.actions)
    trainer = ExperienceReplay(n_actions, seed + 1) if policy == "train" else None
    fixed_action = calibration.best_fixed_active
    field_responses = np.array([action.soma_response_mV for action in calibration.actions])
    # Extending the episode retains the shorter run's exploration schedule.
    anneal_count = min(checkpoints) if checkpoints else len(disturbances)
    with OneCellEnv(BURN_MS + len(disturbances) * trial_ms) as cell:
        geometry = {**cell.geometry, "rest_mV": cell.rest_mV}
        for index, disturbance in enumerate(disturbances):
            record = index in replay_indices
            probe = cell.step_online(None, PROBE_MS, disturbance, replay=record)
            observation_mV = phasor(probe, skip_ms=100.0)
            feature = np.array([observation_mV.real, observation_mV.imag]) / cap
            values, activation = model.predict(feature)
            before = model.snapshot() if record else None
            exploring = False
            if policy == "train":
                epsilon = max(0.12, 0.85 - 0.9 * index / anneal_count)
                exploring = rng.random() < epsilon
                action = int(rng.integers(n_actions)) if exploring else int(np.argmax(values))
            elif policy in ("learned", "untrained", "checkpoint"):
                action = int(np.argmax(values))
            elif policy == "calibrated":
                action = int(np.argmin(np.abs(observation_mV + field_responses)))
            elif policy == "random":
                action = int(rng.integers(n_actions))
            elif policy == "fixed":
                action = fixed_action
            elif policy == "sham":
                action = 0
            else:
                raise ValueError(f"Unknown policy {policy!r}.")

            selected = calibration.actions[action]
            active = cell.step_online(selected.phase_rad, STIM_MS, disturbance,
                                      amplitude_v_per_m=selected.amplitude_v_per_m, replay=record)
            residual = abs(phasor(active, RAMP_MS, RAMP_MS))
            # A field-free baseline term shifts every action score equally at a given observation.
            reward = float(feature @ feature - (residual / cap) ** 2)
            if trainer is not None:
                trainer.learn(model, feature, action, reward)
                if checkpoints is not None and index + 1 in checkpoints:
                    checkpoints[index + 1] = deepcopy(model)
            rest = cell.step_online(None, RECOVERY_MS, disturbance, replay=record)
            stats.append({
                "index": index,
                "started_ms": float(probe.time_ms[0] - DT_MS),
                "context": disturbance.context,
                "drive_nA": disturbance.current_nA,
                "drive_phase_rad": disturbance.phase_rad,
                "probe_uV": 1000 * abs(observation_mV),
                "residual_uV": 1000 * residual,
                "observation": feature.tolist(),
                "action": action,
                "exploration": exploring,
                "reward": reward,
                "predicted_rewards": values.tolist(),
                "hidden_activation": activation.tolist(),
            })
            if record:
                identifier = f"{policy}_{index:03d}"
                for key in probe.replay:
                    traces[f"{identifier}_{key}"] = np.concatenate(
                        [window.replay[key] for window in (probe, active, rest)]
                    )
                stats[-1].update(
                    trace=identifier,
                    weights_before=before,
                    weights_after=model.snapshot(),
                )
    return stats, traces, geometry


def policy_metrics(rows: list[dict], pilot_winners: np.ndarray, n_actions: int) -> dict:
    amplitude = np.array([row["residual_uV"] for row in rows])
    contexts = np.array([row["context"] for row in rows])
    actions = np.array([row["action"] for row in rows])
    return {
        "mean_residual_uV": float(np.mean(amplitude)),
        "rms_residual_uV": float(np.sqrt(np.mean(amplitude ** 2))),
        "pilot_action_agreement": float(np.mean(actions == pilot_winners[contexts])),
        "by_context": [
            {
                "context": label,
                "mean_residual_uV": float(np.mean(amplitude[contexts == i])),
                "action_counts": np.bincount(actions[contexts == i], minlength=n_actions).tolist(),
            } for i, label in enumerate(CONTEXT_LABELS)
        ],
    }


def run(
    output_dir: Path, training_count: int, evaluation_count: int, seed: int, *,
    two_dose: bool = False, checkpoint_count: int | None = None,
) -> dict:
    if checkpoint_count is not None and not 0 < checkpoint_count < training_count:
        raise ValueError("The checkpoint must precede the end of training.")
    start = perf_counter()
    calibration = calibrate(two_dose=two_dose)
    n_actions = len(calibration.actions)
    print(f"Calibration passed. Field-only soma amplitude: {calibration.scale_mV * 1000:.2f} µV.")
    print(f"Pilot phase-action map (µV, {calibration.action_labels}):\n{calibration.residuals_uV}", flush=True)
    train_drive = schedule(calibration, training_count, seed, held_out=False)
    holdout_seed = seed + 10_001
    held_out_drive = schedule(calibration, evaluation_count, holdout_seed, held_out=True)
    model = Bandit(seed + 2, n_actions=n_actions)
    initial = Bandit(seed + 2, n_actions=n_actions)
    checkpoints = {checkpoint_count: None} if checkpoint_count is not None else {}
    train, traces, geometry = run_episode(
        "train", train_drive, calibration, model, seed + 3,
        set(range(4)) | set(range(training_count - 4, training_count)),
        checkpoints=checkpoints,
    )

    print(f"Completed {training_count} online updates. Running matched evaluation.", flush=True)
    results = {}
    evaluation_models = {
        "learned": model, "untrained": initial, "sham": model,
        "fixed": model, "random": model, "calibrated": model,
    }
    if checkpoint_count is not None:
        early_model = checkpoints[checkpoint_count]
        if early_model is None:
            raise RuntimeError("The requested training checkpoint was not saved.")
        evaluation_models["checkpoint"] = early_model
    for policy, weights in evaluation_models.items():
        rows, replay, _ = run_episode(
            policy, held_out_drive, calibration, weights,
            seed + 4, set(range(4)) if policy in ("learned", "sham", "fixed") else set(),
        )
        results[policy] = rows
        traces.update(replay)
        print(f"Evaluated {policy} on {evaluation_count} paired disturbances.", flush=True)

    winners = np.argmin(calibration.residuals_uV, axis=1)
    comparison = {label: policy_metrics(rows, winners, n_actions) for label, rows in results.items()}
    learnt = comparison["learned"]["mean_residual_uV"]
    sham = comparison["sham"]["mean_residual_uV"]
    fixed = comparison["fixed"]["mean_residual_uV"]
    sham_obs = np.array([row["observation"] for row in results["sham"]])
    max_difference = max(
        np.max(np.linalg.norm(
            np.array([row["observation"] for row in rows]) - sham_obs, axis=1
        )) for rows in results.values()
    ) * calibration.scale_mV * 1000

    result = {
        "format_version": 2,
        "simulator_versions": {name: version(name) for name in ("NEURON", "LFPy", "numpy")},
        "seed": seed,
        "holdout_seed": holdout_seed,
        "training_decisions": training_count,
        "checkpoint_decisions": checkpoint_count,
        "evaluation_decisions": evaluation_count,
        "learning": {
            "reward": "(field-free probe amplitude squared - residual amplitude squared) / high-field response squared",
            "replay": "one prior measured outcome sampled per practiced action after each online observation",
            "exploration_anneal_decisions": checkpoint_count or training_count,
        },
        "timing_ms": {
            "dt": DT_MS, "probe": PROBE_MS, "stim": STIM_MS,
            "ramp": RAMP_MS, "recovery": RECOVERY_MS, "replay_dt": REPLAY_DT_MS,
        },
        "temperature_c": TEMPERATURE_C,
        "frequency_hz": FREQUENCY_HZ,
        "peak_field_v_per_m": FIELD_V_PER_M,
        "target_uV": 0.0,
        "contexts": list(CONTEXT_LABELS),
        "action_labels": calibration.action_labels,
        "action_phases_rad": [action.phase_rad for action in calibration.actions],
        "action_amplitudes_v_per_m": [action.amplitude_v_per_m for action in calibration.actions],
        "calibration": {
            "field_only_soma_amplitude_uV": calibration.scale_mV * 1000,
            "smallest_active_soma_amplitude_uV": 1000 * min(
                abs(action.soma_response_mV) for action in calibration.actions[1:]
            ),
            "nominal_large_disturbance_nA": calibration.current_nA,
            "residuals_uV": calibration.residuals_uV.tolist(),
            "pilot_winners": winners.tolist(),
            "fixed_active_action": calibration.best_fixed_active,
        },
        "geometry": {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in geometry.items()},
        "policies": comparison,
        "learned_reduction_vs_sham_percent": 100.0 * (1.0 - learnt / sham),
        "learned_reduction_vs_fixed_active_percent": 100.0 * (1.0 - learnt / fixed),
        "max_paired_probe_difference_uV": float(max_difference),
        "checks": {
            "gain_and_phase_map_passed": True,
            "fixed_step_subthreshold_and_field_removal_passed": True,
            "paired_probe_history_consistent": bool(max_difference < 0.01 * calibration.scale_mV * 1000),
            "learned_beats_sham": bool(learnt < sham),
            "learned_beats_fixed_active": bool(learnt < fixed),
        },
        "wall_seconds": perf_counter() - start,
        "trained_weights": model.snapshot(),
        "checkpoint_weights": {str(count): saved.snapshot() for count, saved in checkpoints.items()},
        "training": train,
        "evaluation": results,
    }
    np.savez_compressed(output_dir / "replay_traces.npz", **traces)
    (output_dir / "experiment.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/ballnstick_online_control_demo")
    parser.add_argument("--training-decisions", type=int, default=240)
    parser.add_argument("--evaluation-decisions", type=int, default=48)
    parser.add_argument("--checkpoint-decisions", type=int)
    parser.add_argument("--seed", type=int, default=61)
    parser.add_argument("--two-dose", action="store_true", help="Add both phases at 0.112 V/m.")
    parser.add_argument("--calibrate-only", action="store_true")
    args = parser.parse_args()
    if args.calibrate_only:
        calibration = calibrate(two_dose=args.two_dose)
        print(f"Field-only soma response: {1000 * calibration.scale_mV:.3f} µV.")
        print(f"Phase-action map ({CONTEXT_LABELS} × {calibration.action_labels}, µV):")
        print(calibration.residuals_uV)
        return
    if args.training_decisions < 8 or args.evaluation_decisions < 4 or any(
        count % 4 for count in (args.training_decisions, args.evaluation_decisions)
    ):
        parser.error("Use balanced multiples of four, with at least eight training and four evaluation decisions.")
    if args.checkpoint_decisions is not None and (
        args.checkpoint_decisions % 4 or not 0 < args.checkpoint_decisions < args.training_decisions
    ):
        parser.error("Use a positive multiple of four below the total training count for the checkpoint.")
    args.output.mkdir(parents=True, exist_ok=False)
    result = run(args.output, args.training_decisions, args.evaluation_decisions, args.seed,
                 two_dose=args.two_dose, checkpoint_count=args.checkpoint_decisions)
    print(json.dumps({
        key: result[key] for key in (
            "policies", "learned_reduction_vs_sham_percent",
            "learned_reduction_vs_fixed_active_percent", "checks", "wall_seconds",
        )
    }, indent=2))
    print(f"Saved experiment and replay traces to {args.output.resolve()}.")


if __name__ == "__main__":
    main()
