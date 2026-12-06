"""Harmonic analysis and resumable result I/O for the field experiments."""

from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = Path(__file__).with_name("protocol.json")
SITES = ("soma", "proximal_apical", "distal_apical", "basal")


def protocol(path=PROTOCOL):
    return json.loads(Path(path).read_text())


def git_revision():
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def provenance(settings):
    from setup.circuits.HumanL5.assets import MODELDB_COMMIT, UPSTREAM_COMMIT

    return {
        "git_commit": git_revision(), "upstream_commit": UPSTREAM_COMMIT, "modeldb_commit": MODELDB_COMMIT,
        "python": platform.python_version(), "platform": platform.platform(), "configuration": settings,
        "dependencies": {name: version(name) for name in (
            "NEURON", "LFPy", "lfpykit", "numpy", "scipy", "mpi4py", "matplotlib",
        )},
    }


def settings_key(settings, *source_names):
    digest = sha256(json.dumps(settings, sort_keys=True).encode())
    package = Path(__file__).parent
    for source in source_names:
        digest.update((package / source).read_bytes())
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_arrays(path, **arrays):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile("wb", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez_compressed(handle, **arrays)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def harmonic_fit(time_ms, values, frequency_hz, *, onset_ms, dt_ms):
    """Fit offset, sin and cos at the integration step's actual input phase."""
    phase = 2 * np.pi * frequency_hz * (time_ms - onset_ms - dt_ms) / 1000
    design = np.column_stack((np.ones_like(phase), np.sin(phase), np.cos(phase)))
    samples = np.asarray(values)
    coefficients = np.linalg.lstsq(design, samples.T, rcond=None)[0].T
    phasor = coefficients[..., 1] + 1j * coefficients[..., 2]
    return phasor


def cycle_windows(settings, frequency_hz):
    period_ms = 1000.0 / frequency_hz
    discard = max(settings["discard_min_cycles"], int(np.ceil(settings["discard_min_ms"] / period_ms)))
    onset_ms = settings["settle_ms"]
    analyze_ms = onset_ms + discard * period_ms
    stop_ms = analyze_ms + settings["analysis_cycles"] * period_ms
    return onset_ms, analyze_ms, stop_ms


def somatic_sag(time_ms, somatic_mV, *, step_onset_ms, step_duration_ms):
    stop = step_onset_ms + step_duration_ms
    baseline = somatic_mV[(time_ms >= step_onset_ms - 50) & (time_ms < step_onset_ms)].mean()
    minimum = somatic_mV[(time_ms >= step_onset_ms) & (time_ms < stop)].min()
    steady = somatic_mV[(time_ms >= stop - 50) & (time_ms < stop)].mean()
    return {"baseline_mV": float(baseline), "minimum_mV": float(minimum),
            "late_mV": float(steady), "sag_mV": float(steady - minimum)}


def cosine_summary(rows):
    """Test the signed complex response against pure axial and planar models."""
    angle = np.deg2rad([row["angle_deg"] for row in rows])
    axial = np.cos(angle)[:, None]
    planar = np.column_stack((axial[:, 0], np.sin(angle)))
    output = {}
    for site in SITES:
        response = np.array([complex(*row["sites"][site]["phasor_uV"]) for row in rows])
        denominator = float(np.vdot(response, response).real)
        if denominator == 0:
            raise ValueError(f"Directional response was exactly zero at {site}.")
        output[site] = {}
        for name, design in (("axial_cosine", axial), ("planar_projection", planar)):
            fitted = design @ np.linalg.lstsq(design, response, rcond=None)[0]
            error = response - fitted
            output[site][f"{name}_relative_rms"] = float(np.sqrt(np.vdot(error, error).real / denominator))
    return output
