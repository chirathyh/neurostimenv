"""Fixed-step, native-temperature isolated-cell recordings."""

from pathlib import Path
import time

import LFPy
from neuron import h
import numpy as np
import pandas as pd

from env.models.neuron.extracellular_online import OnlineExtracellularController
from env.models.neuron.stimulation import make_sinusoidal_electric_field
from setup.circuits.HumanL5.assets import model_directory
from setup.circuits.HumanL5.circuit import isolated_pyramidal_cell
from setup.circuits.mechanisms import load_cortical_mechanisms


ROOT = Path(__file__).resolve().parents[2]
MODELS = {"l23": "Human L2/3", "l5-younger": "Human L5 · younger", "l5-older": "Human L5 · older"}
SITES = ("soma", "proximal_apical", "distal_apical", "basal")


def create_cell(model, dt_ms, duration_ms, *, reference=False):
    load_cortical_mechanisms()
    h.load_file("stdrun.hoc")
    h.load_file("import3d.hoc")
    if model != "l23" and not reference:
        return isolated_pyramidal_cell(model.removeprefix("l5-"), dt=dt_ms, tstop=duration_ms)
    if model == "l23":
        path = ROOT / "setup/circuits/L23Net"
        name, biophys_name = "HL23PYR", "biophys_HL23PYR"
        parameters = pd.read_excel(path / "Circuit_param.xls", sheet_name="SING_CELL_PARAM", index_col=0)
        rotation = {axis: float(parameters.at[f"rotate_{axis}", name]) for axis in ("x", "y")}
        biophys_path = path / f"models/{biophys_name}.hoc"
    else:
        path = model_directory()
        name, biophys_name = "HL5PN1", "biophys_HL5PN1"
        rotation = {"x": 1.57, "y": 3.72}
        suffix = "y" if model == "l5-younger" else "o"
        biophys_path = path / f"models/{biophys_name}{suffix}.hoc"
    morphology = str(path / f"morphologies/{name}.swc")
    cell = LFPy.TemplateCell(
        morphology=morphology, templatefile=str(path / "models/NeuronTemplate.hoc"),
        templatename="NeuronTemplate", templateargs=morphology, nsegs_method=None,
        v_init=-80.0, passive=False, dt=dt_ms, tstart=0.0, tstop=duration_ms, pt3d=True,
        delete_sections=True,
    )
    h.load_file(1, str(biophys_path))
    cell.set_rotation(**rotation)
    getattr(h, biophys_name)(cell.template)
    return cell


def geometry(cell):
    sections = list(cell.allseclist)
    soma = next(section for section in sections if ".soma[" in section.name())
    h.distance(0.0, 0.5, sec=soma)
    segments, kinds, distances, lines, line_indices = [], [], [], [], []
    for section in sections:
        kind = section.name().rsplit(".", 1)[-1].split("[", 1)[0]
        points = np.array([[h.x3d(i, sec=section), h.y3d(i, sec=section), h.z3d(i, sec=section)]
                           for i in range(int(h.n3d(sec=section)))])
        if len(points) > 1:
            arcs = np.array([h.arc3d(i, sec=section) for i in range(len(points))])
            if arcs[-1] > 0:
                offsets = ((arcs[:-1] + arcs[1:]) * section.nseg / (2 * arcs[-1])).astype(int)
                lines.extend(np.stack((points[:-1], points[1:]), axis=1))
                line_indices.extend(len(segments) + np.minimum(offsets, section.nseg - 1))
        for segment in section:
            segments.append(segment)
            kinds.append(kind)
            distances.append(h.distance(segment.x, sec=section))
    kinds = np.array(kinds)
    path_um = np.array(distances)
    xyz_um = np.column_stack([coordinate.mean(axis=1) for coordinate in (cell.x, cell.y, cell.z)])
    if xyz_um.shape[0] != len(segments):
        raise RuntimeError("LFPy coordinates and NEURON segment order differ.")
    apical = np.flatnonzero(kinds == "apic")
    basal = np.flatnonzero(kinds == "dend")
    soma_idx = int(np.argmin(np.where(kinds == "soma", path_um, np.inf)))
    apical_limit = float(path_um[apical].max())
    axis = xyz_um[apical[path_um[apical] >= 0.9 * apical_limit]].mean(axis=0) - xyz_um[soma_idx]
    axis /= np.linalg.norm(axis)
    candidates = [(apical, 100.0), (apical, 0.85 * apical_limit), (basal, 100.0)]
    sites = [soma_idx, *(int(indices[np.argmin(abs(path_um[indices] - target))])
                         for indices, target in candidates)]
    return segments, soma, {
        "xyz_um": xyz_um, "path_um": path_um, "kind": kinds,
        "site_indices": np.asarray(sites), "apical_axis": axis,
        "lines_um": np.asarray(lines), "line_indices": np.asarray(line_indices),
    }


def direction_vector(axis, angle_deg):
    """In the plane containing the apical axis and the projection of shared +x."""
    transverse = np.array([1.0, 0.0, 0.0]) - axis[0] * axis
    if np.linalg.norm(transverse) < 1e-8:
        transverse = np.array([0.0, 1.0, 0.0]) - axis[1] * axis
    transverse /= np.linalg.norm(transverse)
    angle = np.deg2rad(angle_deg)
    return np.cos(angle) * axis + np.sin(angle) * transverse


def fixed_steps(cell, segments, soma, xyz_um, *, dt_ms, sample_ms, duration_ms,
                temperature_c, onset_ms=0.0, frequency_hz=0.0, field_v_per_m=0.0,
                direction=(0.0, 0.0, 1.0), clamp=None):
    """Advance with the same left-boundary field convention as OnlineNeuronEnv."""
    stride = int(round(sample_ms / dt_ms))
    steps = int(round(duration_ms / dt_ms))
    onset_step = int(round(onset_ms / dt_ms))
    if (stride < 1 or not np.isclose(stride * dt_ms, sample_ms)
            or not np.isclose(steps * dt_ms, duration_ms) or steps % stride
            or not np.isclose(onset_step * dt_ms, onset_ms)):
        raise ValueError("Duration and onset must align with the fixed simulation and recording grids.")
    for section in cell.allseclist:
        section.insert("extracellular")
    cvode = h.CVode()
    cvode.active(0)
    cvode.use_fast_imem(1)
    h.celsius, h.dt, h.secondorder = temperature_c, dt_ms, 0
    if clamp is not None:
        delay, width, amplitude = clamp
        current_step = h.IClamp(soma(0.5))
        current_step.delay, current_step.dur, current_step.amp = delay, width, amplitude

    left_field = np.zeros(steps + 1)
    if field_v_per_m:
        waveform = make_sinusoidal_electric_field(
            amplitude_v_per_m=field_v_per_m, frequency_hz=frequency_hz, start_ms=onset_ms,
            duration_ms=duration_ms - onset_ms, dt_ms=dt_ms, include_endpoint=True,
        )
        left_field[onset_step:] = waveform.field_v_per_m
        coupling = OnlineExtracellularController.uniform_field_coupling_mV_per_v_per_m(
            midpoints_um=xyz_um, field_direction=direction,
        )
        pointers, values = h.PtrVector(len(segments)), h.Vector(len(segments))
        for index, segment in enumerate(segments):
            pointers.pset(index, segment._ref_e_extracellular)
        value_view = values.as_numpy()
    voltage_pointers, current_pointers = h.PtrVector(len(segments)), h.PtrVector(len(segments))
    voltage_buffer, current_buffer = h.Vector(len(segments)), h.Vector(len(segments))
    voltage_view, current_view = voltage_buffer.as_numpy(), current_buffer.as_numpy()
    for index, segment in enumerate(segments):
        voltage_pointers.pset(index, segment._ref_v)
        current_pointers.pset(index, segment._ref_i_membrane_)
    spike_times = h.Vector()
    detector = h.NetCon(soma(0.5)._ref_v, None, sec=soma)
    detector.threshold = -10.0
    detector.record(spike_times)
    h.finitialize(-80.0)
    h.fcurrent()

    start = time.perf_counter()
    expected_times = np.arange(steps // stride + 1) * sample_ms
    vmem_mV = np.empty((len(segments), len(expected_times)))
    imem_nA = np.empty_like(vmem_mV)
    # Sample by integer step index. Vector.record(interval) can omit a terminal
    # event when the floating point NEURON clock lands just below it.
    for column in range(len(expected_times)):
        if column:
            if field_v_per_m:
                for magnitude in left_field[(column - 1) * stride:column * stride]:
                    np.multiply(coupling, magnitude, out=value_view)
                    pointers.scatter(values)
                    h.fadvance()
            else:
                for _ in range(stride):
                    h.fadvance()
        voltage_pointers.gather(voltage_buffer)
        current_pointers.gather(current_buffer)
        vmem_mV[:, column] = voltage_view
        imem_nA[:, column] = current_view
    if not np.isclose(h.t, duration_ms, rtol=0, atol=2e-6):
        raise RuntimeError("NEURON stopped away from the requested fixed-step endpoint.")
    sampled_steps = np.arange(steps // stride + 1) * stride
    return {
        "time_ms": expected_times, "voltage_mV": vmem_mV, "current_nA": imem_nA,
        "dipole_nA_um": xyz_um.T @ imem_nA,
        "spikes_ms": spike_times.as_numpy().copy(),
        "field_v_per_m": left_field[np.maximum(sampled_steps - 1, 0)],
        "wall_seconds": time.perf_counter() - start,
    }


def simulate(model, duration_ms, *, dt_ms, sample_ms, temperature_c, onset_ms=0.0,
             frequency_hz=0.0, field_v_per_m=0.0, angle_deg=None, clamp=None, reference=False):
    if model not in MODELS:
        raise ValueError(f"Unknown isolated model {model!r}.")
    cell = create_cell(model, dt_ms, duration_ms, reference=reference)
    try:
        segments, soma, structure = geometry(cell)
        direction = (np.array([0.0, 0.0, 1.0]) if angle_deg is None
                     else direction_vector(structure["apical_axis"], angle_deg))
        data = fixed_steps(
            cell, segments, soma, structure["xyz_um"], dt_ms=dt_ms, sample_ms=sample_ms,
            duration_ms=duration_ms, temperature_c=temperature_c, onset_ms=onset_ms,
            frequency_hz=frequency_hz, field_v_per_m=field_v_per_m, direction=direction, clamp=clamp,
        )
        return structure, direction, data
    finally:
        cell.strip_hoc_objects()
        h("forall delete_section()")
