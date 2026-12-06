"""Run the isolated-cell pilot and resumable direction/frequency sweeps."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import resource
import time

import numpy as np

from .analysis import (
    SITES, cosine_summary, cycle_windows, harmonic_fit, protocol, provenance, settings_key,
    write_arrays, write_json,
)


def conditions(settings):
    frequency = settings["reference_frequency_hz"]
    amplitude = settings["field_v_per_m"]
    yield {"experiment": "A", "frequency_hz": frequency, "amplitude_v_per_m": amplitude, "angle_deg": None}
    for angle in settings["angles_deg"]:
        yield {"experiment": "B", "frequency_hz": frequency, "amplitude_v_per_m": amplitude, "angle_deg": angle}
    for candidate in settings["frequencies_hz"]:
        if candidate != frequency:
            yield {"experiment": "C", "frequency_hz": candidate, "amplitude_v_per_m": amplitude, "angle_deg": None}
    for candidate in settings["amplitude_sweep_hz"]:
        for strength in settings["amplitude_sweep_v_per_m"]:
            if strength != amplitude:
                yield {"experiment": "C", "frequency_hz": candidate, "amplitude_v_per_m": strength, "angle_deg": None}


def case_name(model, case):
    angle = case["angle_deg"]
    orientation = "depth" if angle is None else f"angle-{angle:g}"
    return (f"{model}-{orientation}-{case['frequency_hz']:g}hz-{case['amplitude_v_per_m']:g}vm"
            .replace(".", "p"))


def read_metadata(path, key):
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as arrays:
                metadata = json.loads(str(arrays["metadata"]))
            if metadata.get("cache_key") == key:
                return metadata
        except (OSError, ValueError, KeyError):
            pass
    return None


def _common_options(settings):
    return {name: settings[name] for name in ("dt_ms", "sample_ms", "temperature_c")}


def _sham(model, settings, duration, raw, key):
    from .cell import simulate

    path = raw / f"{model}-sham.npz"
    recorded = read_metadata(path, key)
    if recorded and recorded["duration_ms"] >= duration:
        with np.load(path, allow_pickle=False) as arrays:
            return {name: arrays[name] for name in ("time_ms", "voltage_mV", "current_nA", "dipole_nA_um")}
    _, _, data = simulate(model, duration, **_common_options(settings))
    write_arrays(path, **data, metadata=json.dumps(
        {"duration_ms": duration, "cache_key": key, "model": model},
    ))
    return data


def _run_case(model, case, settings, sham, raw, destination, key, run_provenance):
    from .cell import simulate

    start = time.perf_counter()
    frequency = case["frequency_hz"]
    amplitude = case["amplitude_v_per_m"]
    onset, analyze, stop = cycle_windows(settings, frequency)
    geometry, direction, active = simulate(
        model, stop, onset_ms=onset, frequency_hz=frequency, field_v_per_m=amplitude,
        angle_deg=case["angle_deg"], **_common_options(settings),
    )
    time_ms = active["time_ms"]
    count = len(time_ms)
    np.testing.assert_array_equal(time_ms, sham["time_ms"][:count])
    sham_voltage = sham["voltage_mV"][:, :count]
    delta_uV = 1000.0 * (active["voltage_mV"] - sham_voltage)
    if not np.all(np.isfinite(delta_uV)) or np.any(delta_uV[:, time_ms <= onset] != 0.0):
        raise RuntimeError(f"Invalid voltage or pre-onset active/sham mismatch in {destination.name}.")
    window = (time_ms >= analyze) & (time_ms < stop)
    last_cycle = (time_ms >= stop - 1000.0 / frequency) & (time_ms < stop)
    dt_ms = settings["dt_ms"]
    phasor = harmonic_fit(time_ms[window], delta_uV[:, window], frequency, onset_ms=onset, dt_ms=dt_ms)
    dipole_change = active["dipole_nA_um"] - sham["dipole_nA_um"][:, :count]
    dipole_response = harmonic_fit(time_ms[window], dipole_change[:, window], frequency,
                                   onset_ms=onset, dt_ms=dt_ms)
    samples = geometry["site_indices"]
    metadata = {
        **case, "id": destination.stem, "model": model, "cache_key": key,
        "file": str(destination.relative_to(raw.parent)), "sham_file": f"raw/{model}-sham.npz",
        "git_commit": run_provenance["git_commit"], "upstream_commit": run_provenance["upstream_commit"],
        "field_direction_xyz": direction.tolist(), "apical_axis_xyz": geometry["apical_axis"].tolist(),
        "field_orientation": "shared +z" if case["angle_deg"] is None else "morphology aligned",
        "dt_ms": dt_ms, "sample_ms": settings["sample_ms"], "field_onset_ms": onset,
        "analysis_window_ms": [analyze, stop], "spikes": len(active["spikes_ms"]),
        "max_segment_gain_uV": float(np.max(np.abs(phasor))),
        "dipole_gain_nA_um": np.abs(dipole_response).tolist(),
        "sites": {
            name: {"path_distance_um": float(geometry["path_um"][index]),
                   "position_um": geometry["xyz_um"][index].tolist(),
                   "gain_uV": float(abs(phasor[index])),
                   "sensitivity_mV_per_v_per_m": float(abs(phasor[index]) / (1000 * amplitude)),
                   "phase_lag_deg": float(-np.angle(phasor[index], deg=True)),
                   "phasor_uV": [float(phasor[index].real), float(phasor[index].imag)]}
            for name, index in zip(SITES, samples)
        },
        "wall_seconds": time.perf_counter() - start,
        "worker_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    full_fields = {
        "segment_voltage_mV": active["voltage_mV"].astype("float32"),
        "segment_current_nA": active["current_nA"].astype("float32"),
    } if case["experiment"] == "A" else {}
    write_arrays(
        destination, **geometry, **full_fields,
        metadata=json.dumps(metadata, allow_nan=False), time_ms=time_ms,
        site_active_mV=active["voltage_mV"][samples], site_sham_mV=sham_voltage[samples],
        field_v_per_m=active["field_v_per_m"], dipole_active_nA_um=active["dipole_nA_um"],
        dipole_sham_nA_um=sham["dipole_nA_um"][:, :count], spikes_ms=active["spikes_ms"],
        segment_phasor_uV=phasor, cycle_time_ms=time_ms[last_cycle] - time_ms[last_cycle][0],
        cycle_delta_uV=delta_uV[:, last_cycle].astype("float32"),
        cycle_field_v_per_m=active["field_v_per_m"][last_cycle],
    )
    return metadata


def _model_cases(model, cases, settings, output, key, run_provenance):
    raw = output / "raw"
    raw.mkdir(exist_ok=True, parents=True)
    requests = [(case, raw / f"{case_name(model, case)}.npz") for case in cases]
    ready = {destination: read_metadata(destination, key) for _, destination in requests}
    pending = [(case, destination) for case, destination in requests if ready[destination] is None]
    if not pending:
        return list(ready.values())
    duration = max(cycle_windows(settings, case["frequency_hz"])[-1] for case, _ in pending)
    sham = _sham(model, settings, duration, raw, key)
    failures = []
    for case, destination in pending:
        try:
            ready[destination] = _run_case(
                model, case, settings, sham, raw, destination, key, run_provenance,
            )
            print(f"{destination.stem} complete", flush=True)
        except Exception as error:
            failures.append({"condition": case, "error": f"{type(error).__name__}: {error}"})
            print(f"{destination.stem} failed: {error}", flush=True)
    write_json(output / f"{model}-failures.json", failures)
    if failures:
        raise RuntimeError(f"{model} had {len(failures)} failed conditions. See {model}-failures.json.")
    return list(ready.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--stage", default="all", choices=("pilot", "all"))
    parser.add_argument("--workers", default=3, type=int)
    options = parser.parse_args()
    settings = protocol() if options.config is None else protocol(options.config)
    selected = list(conditions(settings))
    if options.stage == "pilot":
        selected = [case for case in selected if case["experiment"] == "A"]
    options.output.mkdir(exist_ok=True, parents=True)
    run_provenance = provenance(settings)
    cache_key = settings_key(
        {"protocol": settings, "dependencies": run_provenance["dependencies"],
         "upstream": run_provenance["upstream_commit"]}, "cell.py", "analysis.py", "run.py",
    )
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=options.workers, mp_context=get_context("spawn")) as pool:
        pending = [pool.submit(_model_cases, model, selected, settings, options.output,
                               cache_key, run_provenance) for model in settings["models"]]
        results = [row for future in pending for row in future.result()]
    comparisons = {}
    if options.stage == "all":
        for model in settings["models"]:
            directional = [row for row in results if row["model"] == model and row["experiment"] == "B"]
            comparisons[model] = cosine_summary(directional)
    filename = "pilot.json" if options.stage == "pilot" else "isolated_summary.json"
    write_json(options.output / filename, {
        "provenance": run_provenance, "stage": options.stage, "conditions": results,
        "direction_fit": comparisons, "wall_seconds": time.perf_counter() - start,
    })
    print(f"Wrote {len(results)} verified conditions to {options.output / filename}", flush=True)


if __name__ == "__main__":
    main()
