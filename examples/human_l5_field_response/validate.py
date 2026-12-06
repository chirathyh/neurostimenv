"""Check intrinsic morphology, biophysics, voltage traces and field numerics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .analysis import SITES, cycle_windows, harmonic_fit, protocol, provenance, somatic_sag, write_arrays, write_json


def signature(model, *, reference):
    from neuron import h

    from .cell import create_cell, geometry

    cell = create_cell(model, 0.025, 10.0, reference=reference)
    try:
        _, _, structure = geometry(cell)
        channels = sha256()
        for section in cell.allseclist:
            data = section.psection()
            for key in ("density_mechs", "ions", "cm", "Ra"):
                for value in sorted(data[key].items()) if isinstance(data[key], dict) else (data[key],):
                    channels.update(repr(value).encode())
        shape = sha256()
        for key in ("xyz_um", "path_um", "kind", "lines_um"):
            shape.update(structure[key].tobytes())
        return {"segment_count": len(structure["xyz_um"]), "section_count": len(list(cell.allseclist)),
                "morphology_sha256": shape.hexdigest(), "biophysics_sha256": channels.hexdigest()}
    finally:
        cell.strip_hoc_objects()
        h("forall delete_section()")


def _one_model(model, settings, output):
    from env.models.neuron.extracellular_online import OnlineExtracellularController as Field

    from .cell import simulate

    sample_ms, dt_ms = settings["sample_ms"], settings["dt_ms"]
    temperature = settings["temperature_c"]
    common = {"sample_ms": sample_ms, "dt_ms": dt_ms, "temperature_c": temperature}
    dwell = 750.0
    clamp = (dwell, 1000.0, -0.4)
    intrinsic = signature(model, reference=False)
    structure, _, step = simulate(model, 1850.0, clamp=clamp, **common)
    site_indices = structure["site_indices"]
    somatic = step["voltage_mV"][site_indices[0]]
    summary = {"model": model, "intrinsic": intrinsic,
               "sag": somatic_sag(step["time_ms"], somatic,
                                  step_onset_ms=dwell, step_duration_ms=1000.0)}
    if model.startswith("l5-"):
        reference = signature(model, reference=True)
        if intrinsic != reference:
            raise AssertionError(f"{model} differs from the unmodified upstream HOC model.")
        _, _, direct_step = simulate(model, 1850.0, clamp=clamp, reference=True, **common)
        np.testing.assert_allclose(step["voltage_mV"], direct_step["voltage_mV"], rtol=0, atol=1e-9)
        summary["upstream"] = reference
        summary["upstream_step_max_delta_mV"] = float(
            np.max(np.abs(step["voltage_mV"] - direct_step["voltage_mV"]))
        )

    frequency = settings["reference_frequency_hz"]
    onset, analyze, stop = cycle_windows(settings, frequency)
    field_peak = settings["field_v_per_m"]
    conditions = {"onset_ms": onset, "frequency_hz": frequency}
    _, _, sham = simulate(model, stop, **conditions, **common)
    _, direction, active = simulate(model, stop, field_v_per_m=field_peak, **conditions, **common)
    before = sham["time_ms"] <= onset
    np.testing.assert_array_equal(active["voltage_mV"][:, before], sham["voltage_mV"][:, before])
    summary["pre_stimulation_max_delta_mV"] = float(
        np.max(np.abs(active["voltage_mV"][:, before] - sham["voltage_mV"][:, before]))
    )
    if model.startswith("l5-"):
        _, _, direct_sham = simulate(model, stop, reference=True, **conditions, **common)
        np.testing.assert_allclose(sham["voltage_mV"], direct_sham["voltage_mV"], rtol=0, atol=1e-9)
        summary["upstream_sham_max_delta_mV"] = float(
            np.max(np.abs(sham["voltage_mV"] - direct_sham["voltage_mV"]))
        )
    xyz = structure["xyz_um"]
    options = {"midpoints_um": xyz, "field_v_per_m": np.array([field_peak])}
    gradient = Field.uniform_field_potential_mV(**options, field_direction=direction).ravel()
    reversed_gradient = Field.uniform_field_potential_mV(**options, field_direction=-direction).ravel()
    np.testing.assert_array_equal(gradient, -reversed_gradient)
    spread = float(np.ptp(xyz @ direction))
    np.testing.assert_allclose(np.ptp(gradient), field_peak * 1e-3 * spread, rtol=1e-13)
    summary["gradient_reversal_max_error_mV"] = float(np.max(np.abs(gradient + reversed_gradient)))
    summary["extracellular_peak_to_peak_mV"] = float(np.ptp(gradient))

    fine_settings = {**common, "dt_ms": settings["fine_dt_ms"]}
    _, _, fine_sham = simulate(model, stop, **conditions, **fine_settings)
    _, _, fine_active = simulate(model, stop, field_v_per_m=field_peak, **conditions, **fine_settings)
    time_ms = sham["time_ms"]
    fit_mask = (time_ms >= analyze) & (time_ms < stop)
    coarse_uV = 1000 * (active["voltage_mV"][site_indices] - sham["voltage_mV"][site_indices])
    fine_uV = 1000 * (fine_active["voltage_mV"][site_indices] - fine_sham["voltage_mV"][site_indices])
    coarse_phasor = harmonic_fit(time_ms[fit_mask], coarse_uV[:, fit_mask], frequency,
                                 onset_ms=onset, dt_ms=dt_ms)
    fine_phasor = harmonic_fit(time_ms[fit_mask], fine_uV[:, fit_mask], frequency,
                               onset_ms=onset, dt_ms=settings["fine_dt_ms"])
    complex_error = np.abs(coarse_phasor - fine_phasor)
    if not np.all(complex_error <= 0.15 + 0.05 * np.abs(fine_phasor)):
        raise AssertionError(f"{model} failed the predeclared {frequency:g} Hz convergence tolerance: {complex_error}")
    summary["convergence"] = {
        site: {"native_gain_uV": float(abs(a)), "fine_gain_uV": float(abs(b)),
               "complex_error_uV": float(error)}
        for site, a, b, error in zip(SITES, coarse_phasor, fine_phasor, complex_error)
    }
    write_arrays(output / f"validation-{model}.npz", step_time_ms=step["time_ms"], step_soma_mV=somatic,
                 field_time_ms=time_ms, field_delta_uV=coarse_uV, fine_delta_uV=fine_uV)
    write_json(output / f"validation-{model}.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=None)
    options = parser.parse_args()
    settings = protocol() if options.config is None else protocol(options.config)
    options.output.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=len(settings["models"]), mp_context=get_context("spawn")) as pool:
        pending = [pool.submit(_one_model, model, settings, options.output) for model in settings["models"]]
        reports = [future.result() for future in pending]
    l5_sag = {row["model"]: row["sag"]["sag_mV"] for row in reports}
    if "l5-younger" in l5_sag and "l5-older" in l5_sag and l5_sag["l5-older"] <= l5_sag["l5-younger"]:
        raise AssertionError(f"Expected larger sag in the intrinsic older L5 model. Measured {l5_sag}")
    write_json(options.output / "validation.json", {
        "provenance": provenance(settings), "criterion": "complex voltage error <= 0.15 µV + 5% of fine gain",
        "models": reports,
    })
    for report in reports:
        print(report["model"], report["sag"], report.get("upstream_step_max_delta_mV"))


if __name__ == "__main__":
    main()
