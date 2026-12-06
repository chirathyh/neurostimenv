"""True step-wise closed-loop NeuroStimEnv environment.

The human L2/3 and L5 circuits share the same action and observation path.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Sequence

import gym
import neuron
import numpy as np
from LFPy import RecExtElectrode
from lfpykit.eegmegcalc import FourSphereVolumeConductor

from env.eeg import features
from env.models.neuron.extracellular import ExtracellularModels
from env.models.neuron.extracellular_online import OnlineExtracellularController
from env.models.neuron.networkenv_online import (
    OnlineNetworkEnv,
    canonical_fixed_step_boundary,
    initialize_neuron_mpi,
)
from env.models.neuron.stimulation import (
    apply_raised_cosine_block_envelope,
    make_sinusoidal_electric_field,
    make_sinusoidal_stimulation,
)
from setup.circuits.HumanL5.circuit import setup_network as setup_network_l5
from setup.circuits.L23Net.utils import setup_network as setup_network_l23net


def _build_l23net(network, args, mpi):
    options = args.env.get("circuit", {})
    motif = options.get("motif")
    setup_network_l23net(
        network, args, mpi,
        motif=None if motif is None else [(f"HL23{pre}", f"HL23{post}") for pre, post in motif],
        background=bool(options.get("background", True)),
        legacy_stimuli=bool(options.get("published_input", True)),
    )


CIRCUIT_BUILDERS = {"hl23net": _build_l23net, "hl5net": setup_network_l5}


def _seed_synaptic_release(network, seed: int) -> None:
    """Bind independent exponential streams to actual LFPy synaptic targets."""
    for population in network.populations.values():
        for gid, cell in zip(population.gids, population.cells):
            rngs = []
            recurrent = cell.netconsynapses
            external = getattr(cell, "_hoc_synlist", ())
            for index, synapse in enumerate((*recurrent, *external)):
                if hasattr(synapse, "setRNG"):
                    rng = neuron.h.Random()
                    rng.Random123(seed, int(gid), index)
                    rng.negexp(1.0)
                    synapse.setRNG(rng)
                    rngs.append(rng)
            # The MOD POINTER does not keep the Random object alive.
            cell._online_release_rngs = rngs


class OnlineNeuronEnv(gym.Env):
    """A decision-window-level closed-loop environment backed by one NEURON run.

    An optional configure_network callback receives the built network on each
    rank, before finitialize, to attach experiment-specific inputs.
    """

    def __init__(self, args, MPI_VAR, ENV_SEED: int = 0, *, configure_network=None):
        self.args = args
        self._configure_network = configure_network
        self.MPI_VAR = dict(MPI_VAR)
        self.MPI_VAR["GLOBALSEED"] += int(ENV_SEED)
        self.MPI_VAR["SEED"] += int(ENV_SEED)
        self.rank = int(self.MPI_VAR["RANK"])
        self.comm = self.MPI_VAR["COMM"]
        initialize_neuron_mpi(self.comm)
        self.sampling_rate = (1.0 / float(args.env.network.dt)) * 1000.0
        self.phase_rad = 0.0
        self.step_count = 0
        self._closed = False
        self._build_complete = False

        self.network = None
        self.four_sphere_top = None
        self.extracellular = None
        self.extracellular_models = None
        self.online_recording_probes = None
        self.stimulation_controller = None

        self.reset_online()

    def _build(self) -> None:
        circuit_name = str(self.args.env.name)
        builder = CIRCUIT_BUILDERS.get(circuit_name)
        if builder is None:
            available = ", ".join(sorted(CIRCUIT_BUILDERS))
            raise ValueError(f"Unknown online circuit {circuit_name!r}. Available: {available}.")
        if not bool(self.args.env.eeg.measure):
            raise ValueError("OnlineNeuronEnv currently requires env.eeg.measure=true.")

        online_cfg = self.args.env.get("online", {})
        self.network = OnlineNetworkEnv(**self.args.env.networkParameters)
        builder(self.network, self.args, self.MPI_VAR)
        if self._configure_network is not None:
            self._configure_network(self.network)
        if online_cfg.get("reproducible_synapses", False):
            _seed_synaptic_release(self.network, int(self.MPI_VAR["SEED"]))

        self.four_sphere_top = FourSphereVolumeConductor(
            np.asarray(self.args.env.eeg.locations, dtype=np.float64),
            self.args.env.eeg.foursphereheadmodel["radii"],
            self.args.env.eeg.foursphereheadmodel["sigmas"],
        )
        self.extracellular = ExtracellularModels(
            self.args,
            point_source_position_um=self.args.env.ts.get(
                "point_source_position_um", [-10.0, 0.0, 0.0]
            ),
        )
        self.extracellular_models = self.extracellular.get_probes()
        self.online_recording_probes = self.extracellular.get_online_probes()
        lfp = online_cfg.get("lfp_probe")
        if lfp is not None:
            x, y, z = lfp.position_um
            self.online_recording_probes["local_field_potential"] = RecExtElectrode(
                cell=None, x=np.array([x]), y=np.array([y]), z=np.array([z]),
                sigma=float(lfp.sigma_s_per_m), method=str(lfp.method),
            )

        waveform_name = str(online_cfg.get("waveform", "sinusoidal"))
        if waveform_name != "sinusoidal":
            raise ValueError(
                "OnlineNeuronEnv currently supports online.waveform="
                "'sinusoidal' only."
            )
        stimulation_cfg = online_cfg.get("stimulation", {})
        self.stimulation_parameterization = str(
            stimulation_cfg.get(
                "parameterization",
                "point_source_current",
            )
        )
        if self.stimulation_parameterization not in {
            "point_source_current",
            "uniform_field",
        }:
            raise ValueError(
                "online.stimulation.parameterization must be "
                "'point_source_current' or 'uniform_field'."
            )
        self.stimulation_controller = OnlineExtracellularController(
            electrode_index=0,
            points_per_electrode=int(online_cfg.get("points_per_electrode", 5)),
            field_model=str(online_cfg.get("field_model", "inf")),
            field_direction=tuple(
                stimulation_cfg.get("field_direction", [0.0, 0.0, 1.0])
            ),
        )
        default_direction = self.stimulation_controller.field_direction
        raw_montages = stimulation_cfg.get("montages", {})
        self.field_montages: dict[str, np.ndarray] = {
            "default": np.asarray(default_direction, dtype=np.float64)
        }
        for montage_name, montage_direction in raw_montages.items():
            self.field_montages[str(montage_name)] = (
                self.stimulation_controller.normalize_field_direction(
                    montage_direction
                )
            )
        self.default_montage = str(
            stimulation_cfg.get("default_montage", "default")
        )
        if self.default_montage not in self.field_montages:
            raise ValueError(
                "online.stimulation.default_montage must name an entry in "
                "online.stimulation.montages."
            )
        self.stimulation_controller.prepare_network(self.network)
        self.network.initialize_online(
            probes=self.online_recording_probes,
            comm=self.comm,
            max_step_ms=float(online_cfg.get("max_step_ms", 10.0)),
            temperature_mode=str(
                online_cfg.get("temperature_mode", "configured")
            ),
            record_representative_state=bool(
                online_cfg.get("record_representative_state", False)
            ),
            representative_state_interval_ms=float(
                online_cfg.get("representative_state_interval_ms", 1.0)
            ),
            record_population_dipoles=bool(online_cfg.get("record_population_dipoles", False)),
        )

    def _parse_action(
        self,
        action: Sequence[float] | Mapping[str, Any],
    ) -> dict[str, Any]:
        """Normalize legacy or scientific actions into an MPI-safe mapping.

        The legacy two-value uniform-field action remains
        ``[AC amplitude V/m, frequency Hz]``. Mapping actions additionally
        support signed DC, an explicit window-start phase, and either a named
        montage or a direct field direction.
        """
        if self.stimulation_parameterization == "point_source_current":
            if isinstance(action, Mapping):
                amplitude = float(action["amplitude_mA"])
                frequency_hz = float(action["frequency_hz"])
                phase_rad = action.get("phase_rad")
            else:
                if len(action) != 2:
                    raise ValueError("action must be [amplitude, frequency_hz].")
                amplitude = float(action[0])
                frequency_hz = float(action[1])
                phase_rad = None
            if amplitude < 0:
                raise ValueError("Stimulation amplitude must be non-negative.")
            if frequency_hz < 0:
                raise ValueError("Stimulation frequency must be non-negative.")
            return {
                "amplitude_mA": amplitude,
                "frequency_hz": frequency_hz,
                "phase_rad": None if phase_rad is None else float(phase_rad),
            }

        if isinstance(action, Mapping):
            if "amplitude_mA" in action:
                raise ValueError(
                    "Uniform-field actions require ac_amplitude_v_per_m."
                )
            amplitude = float(
                action.get(
                    "ac_amplitude_v_per_m",
                    action.get("amplitude_v_per_m", 0.0),
                )
            )
            dc_offset = float(
                action.get(
                    "dc_offset_v_per_m",
                    action.get("dc_field_v_per_m", 0.0),
                )
            )
            frequency_hz = float(action.get("frequency_hz", 0.0))
            phase_rad = action.get("phase_rad")
            montage_value = action.get(
                "montage",
                action.get("montage_id", self.default_montage),
            )
            direct_direction = action.get("field_direction")
            if direct_direction is not None and (
                "montage" in action or "montage_id" in action
            ):
                raise ValueError(
                    "Specify either field_direction or montage, not both."
                )
            if direct_direction is None:
                montage_name = str(montage_value)
                if montage_name not in self.field_montages:
                    available = ", ".join(sorted(self.field_montages))
                    raise ValueError(
                        f"Unknown field montage {montage_name!r}; available: "
                        f"{available}."
                    )
                direction = self.field_montages[montage_name]
            else:
                montage_name = "custom"
                direction = self.stimulation_controller.normalize_field_direction(
                    direct_direction
                )
        else:
            if len(action) != 2:
                raise ValueError("action must be [amplitude, frequency_hz].")
            amplitude = float(action[0])
            dc_offset = 0.0
            frequency_hz = float(action[1])
            phase_rad = None
            montage_name = self.default_montage
            direction = self.field_montages[montage_name]

        numeric_values = [amplitude, dc_offset, frequency_hz]
        if phase_rad is not None:
            numeric_values.append(float(phase_rad))
        if not np.all(np.isfinite(numeric_values)):
            raise ValueError("Stimulation action values must be finite.")
        if amplitude < 0:
            raise ValueError("AC field amplitude must be non-negative.")
        if frequency_hz < 0:
            raise ValueError("Stimulation frequency must be non-negative.")
        if amplitude > 0.0 and frequency_hz == 0.0:
            raise ValueError(
                "A non-zero AC amplitude requires frequency_hz > 0; use "
                "dc_offset_v_per_m for a DC field."
            )
        return {
            "ac_amplitude_v_per_m": amplitude,
            "dc_offset_v_per_m": dc_offset,
            "frequency_hz": frequency_hz,
            "phase_rad": None if phase_rad is None else float(phase_rad),
            "montage": montage_name,
            "field_direction": [float(value) for value in direction],
        }

    def step_online(
        self,
        action: Sequence[float] | Mapping[str, Any] | None,
        *,
        duration_ms: float | None = None,
        phase_continuous: bool = True,
        ramp_ms: float = 0.0,
        block_envelope: Mapping[str, float] | None = None,
        transition_from_ac_amplitude_v_per_m: float | None = None,
        amplitude_transition_ms: float = 0.0,
    ) -> dict[str, Any] | None:
        """Apply one action, advance one window, then return EEG and spikes."""
        if self._closed:
            raise RuntimeError("Cannot step a closed OnlineNeuronEnv.")
        if self.network is None:
            raise RuntimeError("OnlineNeuronEnv was not built successfully.")

        action_spec = None
        action_error = None
        if self.rank == 0:
            try:
                action_spec = self._parse_action(
                    [0.0, 0.0] if action is None else action
                )
            except (KeyError, TypeError, ValueError) as error:
                action_error = str(error)
        action_spec, action_error = self.comm.bcast(
            (action_spec, action_error), root=0
        )
        if action_error is not None:
            raise ValueError(f"Invalid stimulation action: {action_error}")
        frequency_hz = float(action_spec["frequency_hz"])
        amplitude = float(
            action_spec.get(
                "ac_amplitude_v_per_m",
                action_spec.get("amplitude_mA", 0.0),
            )
        )

        dt_ms = float(self.network.dt)
        start_step = self.network.current_step_index
        start_ms = self.network.canonical_time_ms
        duration_ms = (
            float(self.args.env.simulation.obs_win_len)
            if duration_ms is None
            else float(duration_ms)
        )
        if not np.isfinite(duration_ms) or duration_ms <= 0:
            raise ValueError("duration_ms must be finite and positive.")
        canonical_duration_ms, duration_steps = canonical_fixed_step_boundary(
            duration_ms,
            dt_ms,
            name="duration_ms",
        )
        episode_stop_ms, episode_stop_step = canonical_fixed_step_boundary(
            self.args.env.simulation.duration,
            dt_ms,
            name="simulation.duration",
        )
        if start_step >= episode_stop_step:
            raise RuntimeError(
                f"Episode already ended at t={start_ms} ms "
                f"(duration={episode_stop_ms} ms)."
            )
        stop_step = start_step + duration_steps
        stop_ms = float(stop_step * dt_ms)
        if stop_step > episode_stop_step:
            raise ValueError(
                "The next observation window exceeds simulation.duration: "
                f"start={start_ms}, window={canonical_duration_ms}, "
                f"duration={episode_stop_ms}."
            )
        duration_ms = canonical_duration_ms

        if block_envelope is not None and float(ramp_ms) > 0.0:
            raise ValueError(
                "Use either per-window ramp_ms or block_envelope, not both."
            )
        if (
            transition_from_ac_amplitude_v_per_m is not None
            and self.stimulation_parameterization != "uniform_field"
        ):
            raise ValueError(
                "Amplitude transitions are supported only for uniform fields."
            )

        requested_phase_rad = action_spec.get("phase_rad")
        phase_start_rad = (
            float(requested_phase_rad)
            if requested_phase_rad is not None
            else (self.phase_rad if phase_continuous else 0.0)
        )
        if self.stimulation_parameterization == "uniform_field":
            dc_offset_v_per_m = float(action_spec["dc_offset_v_per_m"])
            field_direction = action_spec["field_direction"]
            waveform = make_sinusoidal_electric_field(
                amplitude_v_per_m=amplitude,
                frequency_hz=frequency_hz,
                start_ms=start_ms,
                duration_ms=duration_ms,
                dt_ms=float(self.network.dt),
                phase_rad=phase_start_rad,
                dc_offset_v_per_m=dc_offset_v_per_m,
                ramp_ms=float(ramp_ms),
                initial_amplitude_v_per_m=(
                    None
                    if transition_from_ac_amplitude_v_per_m is None
                    else float(transition_from_ac_amplitude_v_per_m)
                ),
                amplitude_transition_ms=float(amplitude_transition_ms),
                include_endpoint=True,
            )
        else:
            waveform = make_sinusoidal_stimulation(
                amplitude_mA=amplitude,
                frequency_hz=frequency_hz,
                start_ms=start_ms,
                duration_ms=duration_ms,
                dt_ms=float(self.network.dt),
                phase_rad=phase_start_rad,
                ramp_ms=float(ramp_ms),
                include_endpoint=True,
            )

        block_envelope_metadata = None
        if block_envelope is not None:
            block_start_ms = float(block_envelope["start_ms"])
            block_stop_ms = float(block_envelope["stop_ms"])
            block_ramp_ms = float(block_envelope.get("ramp_ms", 0.0))
            if self.stimulation_parameterization == "uniform_field":
                waveform = replace(
                    waveform,
                    field_v_per_m=apply_raised_cosine_block_envelope(
                        waveform.field_v_per_m,
                        time_ms=waveform.time_ms,
                        block_start_ms=block_start_ms,
                        block_stop_ms=block_stop_ms,
                        ramp_ms=block_ramp_ms,
                    ),
                )
            else:
                waveform = replace(
                    waveform,
                    current_nA=apply_raised_cosine_block_envelope(
                        waveform.current_nA,
                        time_ms=waveform.time_ms,
                        block_start_ms=block_start_ms,
                        block_stop_ms=block_stop_ms,
                        ramp_ms=block_ramp_ms,
                    ),
                )
            block_envelope_metadata = {
                "start_ms": block_start_ms,
                "stop_ms": block_stop_ms,
                "ramp_ms": block_ramp_ms,
            }

        if bool(self.args.env.ts.apply):
            if self.stimulation_parameterization == "uniform_field":
                applied = self.stimulation_controller.apply_uniform_field(
                    network=self.network,
                    field_v_per_m=waveform.field_v_per_m,
                    time_ms=waveform.time_ms,
                    field_direction=field_direction,
                )
            else:
                applied = self.stimulation_controller.apply_waveform(
                    network=self.network,
                    electrode=self.extracellular.electrode,
                    current_nA=waveform.current_nA,
                    time_ms=waveform.time_ms,
                )
        else:
            self.stimulation_controller.clear(self.network)
            applied = None

        result = self.network.advance_online(
            stop_ms=stop_ms,
            before_advance=(
                self.stimulation_controller.set_time
                if bool(self.args.env.ts.apply)
                else None
            ),
        )
        self.phase_rad = waveform.final_phase_rad if phase_continuous else 0.0
        self.step_count += 1

        if self.rank != 0:
            return None
        if result is None:
            raise RuntimeError("Rank 0 did not receive an online simulation result.")

        # LFPy dipole components are in nA µm. The four-sphere helper returns mV.
        raw_dipole_moment = result["probe_data_by_name"][
            "current_dipole_moment"
        ]
        source_um = self.args.env.eeg.get("source_position_um", self.args.env.network.position)
        eeg_mV = self.four_sphere_top.get_dipole_potential(
            raw_dipole_moment,
            np.asarray(source_um, dtype=np.float64),
        )
        eeg_v = np.asarray(eeg_mV, dtype=np.float64) * 1e-3

        displayed_amplitude = (
            abs(float(action_spec["dc_offset_v_per_m"])) + amplitude
            if self.stimulation_parameterization == "uniform_field"
            else amplitude
        )
        action_array = np.asarray(
            [displayed_amplitude, frequency_hz],
            dtype=np.float64,
        )
        feature_dict = features.feature_space(
            eeg=eeg_v,
            fs=self.sampling_rate,
            ts=action_array,
        )
        observation_values = []
        for value in feature_dict.values():
            array = np.asarray(value)
            if array.size != 1:
                raise ValueError(
                    "Online feature_space must return scalar features; "
                    f"received shape {array.shape}."
                )
            observation_values.append(float(array.reshape(-1)[0]))
        observation = np.asarray(observation_values, dtype=np.float64)

        result.update(
            {
                "dipole_nA_um": raw_dipole_moment,
                "eeg_v": eeg_v,
                "observation": observation,
                "observation_features": feature_dict,
                "action": action_array,
                "action_spec": action_spec,
                "stimulation": {
                    "enabled": bool(self.args.env.ts.apply),
                    "parameterization": self.stimulation_parameterization,
                    "applied": applied,
                    "time_ms": waveform.time_ms,
                    "frequency_hz": frequency_hz,
                    "phase_start_rad": float(phase_start_rad),
                    "phase_requested_rad": (
                        None
                        if requested_phase_rad is None
                        else float(requested_phase_rad)
                    ),
                    "phase_stop_rad": float(waveform.final_phase_rad),
                    "phase_continuous": bool(phase_continuous),
                    "block_envelope": block_envelope_metadata,
                    "amplitude_transition": (
                        None
                        if transition_from_ac_amplitude_v_per_m is None
                        else {
                            "from_v_per_m": float(
                                transition_from_ac_amplitude_v_per_m
                            ),
                            "to_v_per_m": amplitude,
                            "duration_ms": float(amplitude_transition_ms),
                        }
                    ),
                    **(
                        {
                            "field_v_per_m": waveform.field_v_per_m,
                            "amplitude_v_per_m": amplitude,
                            "ac_amplitude_v_per_m": amplitude,
                            "dc_offset_v_per_m": dc_offset_v_per_m,
                            "field_direction": np.asarray(
                                field_direction, dtype=np.float64
                            ),
                            "montage": action_spec["montage"],
                        }
                        if self.stimulation_parameterization == "uniform_field"
                        else {
                            "current_nA": waveform.current_nA,
                            "amplitude_mA": amplitude,
                        }
                    ),
                },
                "done": stop_step >= episode_stop_step,
            }
        )
        # The historical first slot remains None unless a local probe is configured.
        lfp_mV = result["probe_data_by_name"].get("local_field_potential")
        if lfp_mV is not None:
            result["lfp_mV"] = lfp_mV
        result["probe_data"] = [lfp_mV, raw_dipole_moment]
        return result

    def analysis_rollout_online(
        self,
        policy_seq,
        *,
        phase_continuous: bool = True,
        ramp_ms: float = 0.0,
        block_envelope: Mapping[str, float] | None = None,
    ):
        """Execute a supplied sequence one genuine online step at a time."""
        outputs = [] if self.rank == 0 else None
        for action in policy_seq:
            result = self.step_online(
                action,
                phase_continuous=phase_continuous,
                ramp_ms=ramp_ms,
                block_envelope=block_envelope,
            )
            if self.rank == 0:
                outputs.append(result)
                if result["done"]:
                    break
        return outputs

    def _release_network_resources(self) -> None:
        """Best-effort release used by reset, close, and failed construction."""
        network = self.network
        controller = self.stimulation_controller

        if controller is not None and network is not None:
            try:
                controller.clear(network)
            except Exception:
                pass

        if network is not None:
            try:
                network.close_online()
            except Exception:
                pass
            try:
                network.pc.gid_clear()
            except Exception:
                pass

            populations = getattr(network, "populations", None)
            if populations is not None:
                for population in list(populations.values()):
                    cells = getattr(population, "cells", None)
                    if cells is None:
                        continue
                    for cell in list(cells):
                        if cell is None:
                            continue
                        try:
                            cell.__del__()
                        except Exception:
                            pass
                    try:
                        population.cells = None
                    except Exception:
                        pass

        self.network = None
        self.stimulation_controller = None
        self.extracellular_models = None
        self.online_recording_probes = None
        self.extracellular = None
        self.four_sphere_top = None

        try:
            neuron.h("forall delete_section()")
        except Exception:
            pass

    def reset_online(self):
        """Build and initialise a fresh episode, returning initial metadata.

        This is the only supported way to restart.  It destroys any prior
        episode and performs exactly one new ``finitialize``; normal
        ``step_online`` calls never reinitialise.
        """
        self._release_network_resources()
        self._closed = False
        self._build_complete = False
        self.phase_rad = 0.0
        self.step_count = 0

        # LFPy uses NumPy's process-local RNG for positions, connectivity,
        # weights and delays.  Reset it at episode construction so independent
        # same-seed online runs are reproducible.
        np.random.seed(int(self.MPI_VAR["SEED"]) + int(self.rank))

        try:
            self._build()
            self._build_complete = True
        except Exception:
            self._release_network_resources()
            self._closed = True
            raise

        if self.rank != 0:
            return None
        return {
            "t_ms": self.network.current_time_ms,
            "step_count": self.step_count,
            "diagnostics": self.network.online_diagnostics(),
        }

    def close(self) -> None:
        """Idempotently release NEURON/LFPy resources."""
        if self._closed:
            return
        self._closed = True
        self._release_network_resources()
