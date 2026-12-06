"""Validate the online path and compare matched four-cell network simulations."""

import argparse
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
import time

from LFPy import Synapse
from mpi4py import MPI
from neuron import h
import numpy as np
from omegaconf import OmegaConf

from env.models.neuron.env_online import OnlineNeuronEnv
from setup.circuits.HumanL5.circuit import POPULATIONS, PUBLISHED_COUNTS

from .analysis import ROOT, harmonic_fit, protocol, provenance, write_arrays, write_json


MODELS = ("l23", "l5-younger", "l5-older")
MOTIF = [("PYR", "PV"), ("PYR", "SST"), ("PV", "PYR"), ("SST", "PYR"), ("VIP", "SST")]
INTERMEDIATE = {"PYR": 28, "SST": 6, "PV": 4, "VIP": 2}
CHANNELS = ("dipole_nA_um", "lfp_mV", "eeg_v")


def configuration(model, settings, temp, duration_ms, *, profile, background, point_source=False):
    layer5 = model.startswith("l5-")
    env_name = "hl5net" if layer5 else "hl23net"
    counts = {name: 1 for name in POPULATIONS}
    if profile != "four":
        counts = INTERMEDIATE if profile == "intermediate" else PUBLISHED_COUNTS
    config = OmegaConf.create({
        "env": OmegaConf.load(ROOT / f"configs/env/{env_name}.yaml"),
        "experiment": {"dir": temp, "debug": profile != "full"},
    })
    env = config.env
    env.debug_n_neurons = counts
    env.simulation.duration = duration_ms
    env.network.dt = settings["dt_ms"]
    env.network.celsius = settings["temperature_c"]
    if layer5:
        env.circuit.variant = model.removeprefix("l5-")
    else:
        env.simulation.MDD = False
    env.circuit = OmegaConf.merge(env.get("circuit", {}), {
        "background": background, "published_input": False,
        "motif": MOTIF if profile == "four" else None,
    })
    env.online.reproducible_synapses = True
    env.online.record_representative_state = profile == "four"
    env.online.record_population_dipoles = profile == "four"
    env.online.lfp_probe = {
        "position_um": [0.0, 0.0, -2250.0 if layer5 else -1025.0],
        "sigma_s_per_m": 0.3, "method": "pointsource",
    }
    if point_source:
        env.online.stimulation.parameterization = "point_source_current"
    return config, counts


def episode(model, settings, windows, *, background=False, profile="four", input_spec=None,
            point_source=False, synaptic_drive=None):
    world = MPI.COMM_WORLD
    seed = settings["network_seed"]
    duration = sum(span for span, _ in windows)
    mpi = {"COMM": world, "SIZE": world.size, "RANK": world.rank, "GLOBALSEED": seed, "SEED": seed * 10_000}
    stimuli = []

    def configure_network(network):
        name = POPULATIONS["PYR"] if model.startswith("l5-") else "HL23PYR"
        for cell in network.populations[name].cells:
            if input_spec is not None:
                soma = network._section_by_label(cell, "soma")
                for delay, width, amplitude in input_spec:
                    clamp = h.IClamp(soma(0.5))
                    clamp.delay, clamp.dur, clamp.amp = delay, width, amplitude
                    stimuli.append(clamp)
            if synaptic_drive is not None:
                times, conductance = synaptic_drive
                index = int(cell.get_idx(section="soma")[0])
                synapse = Synapse(cell, idx=index, syntype="Exp2Syn", tau1=0.3, tau2=3.0,
                                  e=0.0, weight=conductance, record_current=False)
                synapse.set_spike_times(times)
                stimuli.append(synapse)

    start = time.perf_counter()
    with TemporaryDirectory(prefix="neurostimenv-network-") as temp:
        config, counts = configuration(model, settings, temp, duration, profile=profile,
                                       background=background, point_source=point_source)
        env = OnlineNeuronEnv(config, mpi, configure_network=configure_network)
        try:
            build_seconds = time.perf_counter() - start
            results = [env.step_online(action, duration_ms=span) for span, action in windows]
            local_rng_count = sum(len(cell._online_release_rngs)
                                  for population in env.network.populations.values() for cell in population.cells)
            release_rngs = world.reduce(local_rng_count, root=0)
        finally:
            env.close()
        if any(world.allgather(len(list(h.allsec())))):
            raise RuntimeError("Online close left NEURON sections alive.")
    rss_kib = world.reduce(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, op=MPI.MAX, root=0)
    if world.rank != 0:
        return None, None

    data = {name: np.concatenate([row[name] for row in results], axis=-1) for name in CHANNELS}
    dipoles = [name for name in results[0]["probe_names"] if name.startswith("dipole_")]
    for name in dipoles:
        data[name] = np.concatenate([row["probe_data_by_name"][name] for row in results], axis=-1)
    if dipoles:
        np.testing.assert_allclose(sum(data[name] for name in dipoles), data["dipole_nA_um"], atol=5e-9, rtol=1e-10)
    for population in results[0]["spikes"]:
        data[f"spikes_{population}_ms"] = np.concatenate([row["spikes"][population]["times_ms"] for row in results])
        data[f"spike_gids_{population}"] = np.concatenate([row["spikes"][population]["gids"] for row in results])
    for key in results[0]["representative_state"]:
        record = results[0]["representative_state"][key]
        dendrite = "apic_distal_voltage_mV" if "apic_distal_voltage_mV" in record else "dendrite_voltage_mV"
        for site, sample_key in (("soma", "soma_voltage_mV"), ("dendrite", dendrite)):
            data[f"{key}_{site}_mV"] = np.concatenate(
                [row["representative_state"][key][sample_key] for row in results]
            )
    data["time_ms"] = np.concatenate([row["time_ms"] for row in results])
    waveform_key = "current_nA" if point_source else "field_v_per_m"
    data[waveform_key] = np.concatenate([row["stimulation"][waveform_key][:-1] for row in results])
    if not all(np.all(np.isfinite(value)) for value in data.values()):
        raise RuntimeError("Nonfinite values in the network simulation.")
    return data, {
        "build_seconds": build_seconds, "wall_seconds": time.perf_counter() - start,
        "peak_rss_per_rank_kib": rss_kib, "ranks": world.size, "release_rng_count": release_rngs,
        "population_sizes": counts, "windows_ms": [span for span, _ in windows],
        "lfp_position_um": list(config.env.online.lfp_probe.position_um),
        "eeg_source_um": list(config.env.eeg.get("source_position_um", config.env.network.position)),
    }


def validate_online(model, settings, output):
    field = {"ac_amplitude_v_per_m": 0.2, "frequency_hz": 10.0}
    zero = {"ac_amplitude_v_per_m": 0.0, "frequency_hz": 10.0}
    rest = [(20.0, None)]
    background = True
    input_pulse = [(15.0, 5.0, 1.0)]
    arguments = {"background": background, "input_spec": input_pulse}
    a, first = episode(model, settings, rest + [(40.0, None)], **arguments)
    b, _ = episode(model, settings, [(60.0, None)], **arguments)
    z, _ = episode(model, settings, rest + [(40.0, zero)], **arguments)
    active, pairing = episode(model, settings, rest + [(40.0, field)], **arguments)
    divided, _ = episode(model, settings, rest + [(20.0, field), (20.0, field)], **arguments)
    current, _ = episode(model, settings, [(10.0, [0.0000002, 10.0])], point_source=True)
    if MPI.COMM_WORLD.rank != 0:
        return

    np.testing.assert_array_equal(a["time_ms"], b["time_ms"])
    differences = {}
    before = a["time_ms"] <= 20.0
    for label, left, right in (("sham_split", a, b), ("zero_vs_sham", z, a),
                               ("active_split", divided, active), ("before_field", active, a)):
        differences[label] = {}
        selector = before if label == "before_field" else slice(None)
        for channel in CHANNELS:
            error = left[channel][..., selector] - right[channel][..., selector]
            differences[label][channel] = float(np.max(np.abs(error)))
            np.testing.assert_allclose(error, 0, rtol=0, atol=2e-8 if channel == "dipole_nA_um" else 1e-11)
    assert pairing["release_rng_count"] > 0 and np.max(np.abs(current["current_nA"])) > 0
    write_json(output / f"network-validation-{model}-r{MPI.COMM_WORLD.size}.json", {
        "model": model, "provenance": provenance(settings), "protocol": first,
        "comparison_max_absolute_errors": differences,
        "point_source_peak_current_nA": float(np.max(np.abs(current["current_nA"]))),
        "sham_spikes": {name: len(values) for name, values in a.items() if name.startswith("spikes_")},
    })
    print(f"{model} online validation passed on {MPI.COMM_WORLD.size} MPI rank(s)")


def experiment(model, settings, output, *, drive, synaptic_weight_uS):
    total = settings["network_duration_ms"]
    onset = settings["network_field_onset_ms"]
    frequency = settings["reference_frequency_hz"]
    strength = settings["field_v_per_m"]
    field = {"ac_amplitude_v_per_m": strength, "frequency_hz": frequency}
    times = np.arange(settings["network_input_delay_ms"], total, 1000 / frequency)
    if drive == "synaptic":
        stimulus = {"type": "Exp2Syn", "target": "pyramidal soma", "times_ms": times.tolist(),
                    "conductance_uS": synaptic_weight_uS, "rise_ms": 0.3, "decay_ms": 3.0,
                    "reversal_mV": 0.0}
        input_options = {"synaptic_drive": (times, synaptic_weight_uS)}
    else:
        pulses = [(float(delay), settings["network_input_width_ms"], settings["network_input_nA"])
                  for delay in times]
        stimulus = {"type": "IClamp", "delay_width_amplitude_ms_ms_nA": pulses}
        input_options = {"input_spec": pulses}
    windows = [(onset, None), (total - onset, None)]
    sham, sham_metadata = episode(model, settings, windows, **input_options)
    active, metadata = episode(model, settings, [(onset, None), (total - onset, field)], **input_options)
    if MPI.COMM_WORLD.rank != 0:
        return
    before = active["time_ms"] <= onset
    for name in CHANNELS:
        np.testing.assert_array_equal(active[name][..., before], sham[name][..., before])
    time_ms = active["time_ms"]
    fit = (time_ms > onset + 1000.0 / frequency) & (time_ms <= total)
    response = {}
    for key in ("lfp_mV", "eeg_v", *(name for name in active if name.startswith("dipole_"))):
        baseline, treated = sham[key][..., fit], active[key][..., fit]
        response[key] = {}
        for tag, values in (("sham", baseline), ("active", treated), ("active_minus_sham", treated - baseline)):
            phasor = harmonic_fit(time_ms[fit], values, frequency, onset_ms=onset, dt_ms=settings["dt_ms"])
            response[key][f"{tag}_gain"] = np.abs(phasor).tolist()
    soma = {}
    representative_fit = ((np.arange(1, int(total) + 1) > onset + 1000.0 / frequency)
                          & (np.arange(1, int(total) + 1) <= total))
    for name in active:
        if name.endswith("_soma_mV") or name.endswith("_dendrite_mV"):
            soma[name] = float(np.max(np.abs(active[name][representative_fit] - sham[name][representative_fit])) * 1000)
    write_arrays(output / f"network-{model}.npz", time_ms=time_ms,
                 **{f"{arm}_{key}": values for arm, data in (("sham", sham), ("active", active))
                    for key, values in data.items() if key != "time_ms"})
    write_json(output / f"network-{model}.json", {
        "model": model, "provenance": provenance(settings), "motif": MOTIF, "stimulus": stimulus,
        "active": metadata, "sham": sham_metadata, "analysis_window_ms": [onset + 1000.0 / frequency, total],
        "frequency_hz": frequency, "amplitude_v_per_m": strength, "harmonic_gains": response,
        "representative_max_absolute_polarization_uV": soma,
        "spikes": {arm: {name: len(v) for name, v in data.items() if name.startswith("spikes_")}
                   for arm, data in (("sham", sham), ("active", active))},
    })
    print(f"{model} matched four-cell conditions complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--mode", choices=("validate", "experiment", "smoke"), default="experiment")
    parser.add_argument("--profile", choices=("four", "intermediate", "full"), default="four")
    parser.add_argument("--duration-ms", default=10.0, type=float)
    parser.add_argument("--drive", choices=("synaptic", "current-step"), default="synaptic")
    parser.add_argument("--synaptic-weight-us", type=float, default=0.001)
    options = parser.parse_args()
    settings = protocol() if options.config is None else protocol(options.config)
    if options.mode == "validate":
        validate_online(options.model, settings, options.output)
    elif options.mode == "experiment":
        if not np.isfinite(options.synaptic_weight_us) or options.synaptic_weight_us <= 0:
            parser.error("--synaptic-weight-us must be finite and positive.")
        experiment(options.model, settings, options.output, drive=options.drive,
                   synaptic_weight_uS=options.synaptic_weight_us)
    else:
        data, metadata = episode(options.model, settings, [(options.duration_ms, None)],
                                 background=True, profile=options.profile)
        if MPI.COMM_WORLD.rank == 0:
            filename = f"network-smoke-{options.model}-{options.profile}-r{MPI.COMM_WORLD.size}.json"
            write_json(options.output / filename, {"model": options.model, "profile": options.profile,
                       "sample_count": len(data["time_ms"]), "provenance": provenance(settings), **metadata})
            print(f"Wrote {filename}")


if __name__ == "__main__":
    main()
