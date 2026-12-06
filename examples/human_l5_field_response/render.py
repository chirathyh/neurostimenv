"""Create scientific figures, data for the browser, and measured-response movies."""

import argparse
import json
from pathlib import Path
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

from examples.ball_and_stick.render import (
    BACKGROUND, BLUE, BRAND_TEAL, CORAL, GRID, INK, MEMBRANE_COLORS, MUTED, SURFACE,
    TEAL, add_logo, style,
)

from .analysis import SITES, write_json


MODELS = {
    "l23": ("Human L2/3", BLUE),
    "l5-younger": ("Human L5 · younger", TEAL),
    "l5-older": ("Human L5 · older", CORAL),
}
SITE_LABELS = ("Soma", "Proximal apical", "Distal apical", "Basal")
GAIN_COLORS = LinearSegmentedColormap.from_list("polarization_gain", (GRID, BRAND_TEAL, TEAL))
MORPHOLOGY_OUTLINE = "#96aebf"
CREDIT = "Human L5 models by Guet-McCreight et al. (2023)"


def _select(rows, model, frequency=10, amplitude=0.2, angle=None):
    return next(row for row in rows if row["model"] == model and row["frequency_hz"] == frequency
                and row["amplitude_v_per_m"] == amplitude and row["angle_deg"] == angle)


def _load(result, row, *keys):
    with np.load(result / row["file"], allow_pickle=False) as data:
        return {key: data[key] for key in keys}


def _figure_heading(figure, title, subtitle, *, title_size=16):
    figure.get_layout_engine().set(rect=(0.045, 0.04, 0.91, 0.765))
    figure.text(0.055, 0.926, title, color=INK, fontsize=title_size, weight="bold", va="center")
    figure.text(0.055, 0.861, subtitle, color=MUTED, fontsize=10.5, va="center")
    add_logo(figure)


def _save_figure(figure, output, name):
    for suffix in ("png", "pdf"):
        figure.savefig(output / f"{name}.{suffix}", dpi=300)
    plt.close(figure)


def _depth_projection(lines, soma):
    return (lines - soma)[..., [0, 2]]


def polarization_figure(result, output, records):
    rows = [_select(records, model) for model in MODELS]
    keys = ("xyz_um", "site_indices", "lines_um", "line_indices", "segment_phasor_uV")
    arrays = [_load(result, row, *keys) for row in rows]
    projections = [_depth_projection(data["lines_um"], data["xyz_um"][data["site_indices"][0]])
                   for data in arrays]
    points = np.concatenate([path.reshape(-1, 2) for path in projections])
    bounds = points.min(axis=0) - 50, points.max(axis=0) + 50
    norm = Normalize(0, np.ceil(max(row["max_segment_gain_uV"] for row in rows) / 10) * 10)
    fig = plt.figure(figsize=(11.7, 7.6), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[2.3, 1])
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    for axis, model, path, data in zip(axes, MODELS, projections, arrays):
        collection = LineCollection(path, cmap=GAIN_COLORS, norm=norm, linewidths=0.85)
        collection.set_array(np.abs(data["segment_phasor_uV"][data["line_indices"]]))
        axis.add_collection(collection)
        axis.set(xlim=(bounds[0][0], bounds[1][0]), ylim=(bounds[0][1], bounds[1][1]),
                 xlabel="x from soma (µm)", title=MODELS[model][0], aspect="equal")
        sites = data["xyz_um"][data["site_indices"]] - data["xyz_um"][data["site_indices"][0]]
        axis.scatter(sites[:, 0], sites[:, 2], s=17, facecolors=SURFACE, edgecolors=INK, zorder=3)
    axes[0].set_ylabel("Depth axis from soma (µm)")
    fig.colorbar(collection, ax=axes, shrink=0.72, label="10 Hz polarization gain (µV)")
    bars = fig.add_subplot(grid[1, :])
    index = np.arange(len(SITES))
    for offset, (model, row) in enumerate(zip(MODELS, rows)):
        values = [row["sites"][site]["gain_uV"] for site in SITES]
        bars.bar(index + (offset - 1) * 0.23, values, width=0.21,
                 color=MODELS[model][1], label=MODELS[model][0])
    bars.set(xticks=index, xticklabels=SITE_LABELS, ylabel="Polarization gain (µV)",
             ylim=(0, 1.23 * max(row["sites"]["distal_apical"]["gain_uV"] for row in rows)))
    bars.legend(frameon=False, ncols=3, loc="upper left")
    _figure_heading(fig, "Same field, different polarization",
                    "0.2 V/m peak · 10 Hz · anatomical +z · active minus matched sham")
    _save_figure(fig, output, "A_polarization")


def direction_figure(output, rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), subplot_kw={"projection": "polar"}, layout="constrained")
    for site, title, axis in zip(("soma", "distal_apical"), ("Soma", "Distal apical"), axes):
        axis.set_theta_zero_location("N")
        axis.set_theta_direction(-1)
        axis.set_thetamin(0)
        axis.set_thetamax(180)
        axis.set_thetagrids([0, 45, 90, 135, 180])
        axis.set_title(f"{title} gain (µV)")
        for model, (label, color) in MODELS.items():
            sampled = sorted((row for row in rows if row["model"] == model and row["experiment"] == "B"),
                             key=lambda row: row["angle_deg"])
            angles = np.radians([row["angle_deg"] for row in sampled])
            gain = [row["sites"][site]["gain_uV"] for row in sampled]
            axis.plot(angles, gain, "o-", color=color, label=label)
        axis.grid(alpha=0.28)
    axes[1].legend(loc="center left", bbox_to_anchor=(1.04, 0.5), frameon=False)
    _figure_heading(fig, "Polarization rotates with the field",
                    "Field angle from the apical axis, rotated toward anatomical +x")
    _save_figure(fig, output, "B_direction")


def frequency_figures(output, records):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7), sharex=True, layout="constrained")
    for column, site in enumerate(("soma", "distal_apical")):
        for model, (label, color) in MODELS.items():
            rows = sorted((row for row in records if row["model"] == model and row["angle_deg"] is None
                           and row["amplitude_v_per_m"] == 0.2), key=lambda row: row["frequency_hz"])
            freq = [row["frequency_hz"] for row in rows]
            gain = [row["sites"][site]["gain_uV"] for row in rows]
            phase = np.rad2deg(np.unwrap(np.deg2rad([row["sites"][site]["phase_lag_deg"] for row in rows])))
            axes[0, column].semilogx(freq, gain, "o-", color=color, label=label)
            axes[1, column].semilogx(freq, phase, "o-", color=color)
        axes[0, column].set_title("Soma" if column == 0 else "Distal apical")
        axes[1, column].set(xlabel="Frequency (Hz)", xticks=freq, xticklabels=[f"{f:g}" for f in freq])
    for axis in axes.flat:
        axis.grid(alpha=0.22)
    axes[0, 0].set_ylabel("Polarization gain (µV)")
    axes[1, 0].set_ylabel("Phase lag (degrees, unwrapped)")
    axes[0, 1].legend(frameon=False, loc="upper right")
    _figure_heading(fig, "Frequency response", "Shared 0.2 V/m peak field in anatomical +z")
    _save_figure(fig, output, "C_frequency")

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2), layout="constrained")
    for frequency, axis in zip((10, 40), axes):
        for model, (label, color) in MODELS.items():
            rows = sorted((row for row in records if row["model"] == model
                           and row["angle_deg"] is None and row["frequency_hz"] == frequency),
                          key=lambda row: row["amplitude_v_per_m"])
            strength = [row["amplitude_v_per_m"] for row in rows]
            axis.plot(strength, [row["sites"]["distal_apical"]["gain_uV"] for row in rows],
                      "s-", color=color, label=label)
            axis.plot(strength, [row["sites"]["soma"]["gain_uV"] for row in rows], "o--", color=color)
        axis.set(title=f"{frequency} Hz", xlabel="Peak field (V/m)", xticks=strength)
        axis.grid(alpha=0.22)
    axes[0].set_ylabel("Polarization gain (µV)")
    axes[1].legend(frameon=False)
    _figure_heading(fig, "Weak-field scaling", "Somatic response (circles) · distal apical response (squares)")
    _save_figure(fig, output, "C_amplitude")


def sag_figure(result, output):
    fig, axis = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
    for model, (label, color) in MODELS.items():
        with np.load(result / "validation" / f"validation-{model}.npz", allow_pickle=False) as data:
            times = data["step_time_ms"] - 750.0
            clip = (times >= -100.0) & (times <= 1100.0)
            axis.plot(times[clip], data["step_soma_mV"][clip], label=label, color=color, lw=1.6)
    axis.axvspan(0, 1000, color=GRID, alpha=0.55, label="Current step")
    axis.set(xlabel="Time from step onset (ms)", ylabel="Somatic membrane potential (mV)")
    axis.legend(frameon=False)
    _figure_heading(fig, "Intrinsic current-step validation", "−400 pA somatic current step for 1 s")
    _save_figure(fig, output, "validation_sag")


def _network_data(result, model):
    with np.load(result / "network" / f"network-{model}.npz", allow_pickle=False) as arrays:
        return {key: arrays[key] for key in ("time_ms", "active_field_v_per_m",
                 "sham_dipole_nA_um", "active_dipole_nA_um", "active_lfp_mV", "sham_lfp_mV")}


def network_figure(result, output):
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 7.2), sharex=True, sharey="row", layout="constrained")
    for column, (model, (label, color)) in enumerate(MODELS.items()):
        data = _network_data(result, model)
        times = data["time_ms"]
        mask = times >= 145
        active = data["active_dipole_nA_um"][2]
        sham = data["sham_dipole_nA_um"][2]
        axes[0, column].plot(times[mask], sham[mask], "--", color=MUTED, lw=1, label="Sham")
        axes[0, column].plot(times[mask], active[mask], color=color, lw=1, label="Active")
        axes[1, column].plot(times[mask], (active - sham)[mask], color=color, lw=1.25)
        lfp_change = (data["active_lfp_mV"] - data["sham_lfp_mV"])[0] * 1e6
        axes[2, column].plot(times[mask], lfp_change[mask], color=color, lw=1.25)
        axes[0, column].set_title(label)
        axes[2, column].set_xlabel("Simulation time (ms)")
    for axis in axes.flat:
        axis.axvline(250, ls=":", color=MUTED, lw=0.8)
        axis.grid(alpha=0.18)
    axes[0, 0].set_ylabel("Depth dipole (nA·µm)")
    axes[1, 0].set_ylabel("Δ dipole (nA·µm)")
    axes[2, 0].set_ylabel("Δ local potential (nV)")
    _figure_heading(fig, "Matched four-cell circuits", "0.2 V/m peak · 10 Hz · field starts at 250 ms")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.055, 0.806),
               ncols=2, frameon=False, borderaxespad=0)
    _save_figure(fig, output, "D_network")


def browser_data(result, output, summary):
    conditions = []
    for row in summary["conditions"]:
        data = _load(result, row, "cycle_time_ms", "cycle_delta_uV", "cycle_field_v_per_m", "site_indices")
        take = np.linspace(0, len(data["cycle_time_ms"]) - 1, min(len(data["cycle_time_ms"]), 96), dtype=int)
        conditions.append({
            **{key: row[key] for key in ("id", "model", "experiment", "frequency_hz", "amplitude_v_per_m",
               "angle_deg", "field_orientation", "field_direction_xyz", "analysis_window_ms", "sites", "file",
               "git_commit", "upstream_commit", "dt_ms", "sample_ms")},
            "cycle_time_ms": np.round(data["cycle_time_ms"][take], 4).tolist(),
            "field_v_per_m": np.round(data["cycle_field_v_per_m"][take], 6).tolist(),
            "measured_delta_uV": {site: np.round(data["cycle_delta_uV"][idx, take].astype(float), 4).tolist()
                                  for site, idx in zip(SITES, data["site_indices"])},
        })
    write_json(output / "browser_data.json", {
        "schema_version": 1, "source": "Guet-McCreight et al. (2023), DOI 10.1093/cercor/bhac348",
        "model_labels": {name: label for name, (label, _) in MODELS.items()},
        "polarization": "Active minus matched sham transmembrane voltage in µV",
        "raw_file_root": "results/human_l5_field_response", "conditions": conditions,
    })


def _writer(fps, title="Same Electric Field, Different Neurons"):
    return FFMpegWriter(fps=fps, codec="libx264", bitrate=8500,
                        extra_args=["-pix_fmt", "yuv420p", "-threads", "2", "-movflags", "+faststart"],
                        metadata={"title": title, "comment": f"NeuroStimEnv · {CREDIT}"})


def _movie_inputs(result, records, scenes):
    clips = []
    for label, frequency, angle in scenes:
        scene = []
        for model in MODELS:
            row = _select(records, model, frequency=frequency, angle=angle)
            data = _load(result, row, "xyz_um", "site_indices", "lines_um", "line_indices",
                         "cycle_delta_uV", "cycle_field_v_per_m")
            scene.append((row, data))
        clips.append((label, scene))
    return clips


def _movie_voltage_limit(clips):
    peak = max(np.max(np.abs(data["cycle_delta_uV"])) for _, scene in clips for _, data in scene)
    return np.ceil(peak / 10) * 10


def movie(path, clips, *, dpi, frame_count=48, fps=24, limit_uV=None):
    arrays = [data for _, scene in clips for _, data in scene]
    if limit_uV is None:
        limit_uV = _movie_voltage_limit(clips)
    norm = Normalize(-limit_uV, limit_uV)
    coords = np.concatenate([_depth_projection(d["lines_um"], d["xyz_um"][d["site_indices"][0]])
                             .reshape(-1, 2) for d in arrays])
    low, high = coords.min(axis=0) - 55, coords.max(axis=0) + 55
    fig = plt.figure(figsize=(16, 9), facecolor=BACKGROUND)
    add_logo(fig)
    fig.text(0.055, 0.922, "Same Electric Field, Different Neurons", color=INK, fontsize=26, weight="bold")
    fig.text(0.055, 0.874, "Measured polarization in reconstructed human cortical models",
             color=MUTED, fontsize=13)
    banner = fig.add_axes([0.055, 0.802, 0.89, 0.056])
    banner.set_axis_off()
    banner.add_patch(Rectangle((0, 0), 1, 1, transform=banner.transAxes, color=SURFACE, linewidth=0))
    subtitle = banner.text(0.019, 0.49, "", color=TEAL, fontsize=12, weight="bold", va="center")
    banner.text(0.71, 0.49, "Field cycle", color=MUTED, fontsize=10, va="center")
    waveform = fig.add_axes([0.76, 0.815, 0.158, 0.029])
    waveform.set_axis_off()
    waveform.set_xlim(0, 1)
    waveform.axhline(0, color=GRID, lw=0.8)
    field_line, = waveform.plot([], [], color=TEAL, lw=1.45)
    field_cursor = waveform.axvline(0, color=MUTED, lw=0.85)
    panels = []
    for index, (label, model_color) in enumerate(MODELS.values()):
        left = 0.056 + index * 0.318
        fig.text(left, 0.772, label, color=model_color, fontsize=16.5, weight="bold")
        morph = fig.add_axes([left, 0.368, 0.26, 0.392], facecolor=BACKGROUND)
        morph.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect="equal")
        morph.axis("off")
        outline = LineCollection([], colors=MORPHOLOGY_OUTLINE, linewidths=1.65)
        lines = LineCollection([], cmap=MEMBRANE_COLORS, norm=norm, linewidths=1.10)
        morph.add_collection(outline)
        morph.add_collection(lines)
        sites = morph.scatter([np.nan, np.nan], [np.nan, np.nan], s=27,
                              edgecolors=SURFACE, facecolors=[BLUE, TEAL], zorder=3)
        length = 250
        morph.plot([low[0] + 25, low[0] + 25 + length], [low[1] + 50] * 2, color=MUTED, lw=1.3)
        morph.text(low[0] + 25, low[1] + 75, "250 µm", color=MUTED, fontsize=8)
        center = low + np.array([0.86, 0.70]) * (high - low)
        arrow = FancyArrowPatch(center, center + [0, 150], color=TEAL, arrowstyle="-|>", mutation_scale=13)
        morph.add_patch(arrow)
        morph.text(0.86, 0.55, "E", color=TEAL, fontsize=11, transform=morph.transAxes, ha="center")

        trace = fig.add_axes([left + 0.014, 0.185, 0.233, 0.15], facecolor=SURFACE)
        trace.set(xlim=(0, 1), ylim=(-limit_uV, limit_uV), xticks=[0, 0.5, 1],
                  xticklabels=["0", "½", "1"], yticks=[-limit_uV, 0, limit_uV])
        trace.tick_params(colors=MUTED, labelsize=8, length=0)
        trace.grid(axis="y", alpha=0.55)
        trace.set_title("Δ membrane voltage (µV) · one field cycle", color=MUTED, fontsize=9)
        soma, = trace.plot([], [], color=BLUE, lw=1.55)
        distal, = trace.plot([], [], color=TEAL, lw=1.55)
        cursor = trace.axvline(0, color=MUTED, alpha=0.65, lw=0.9)
        soma_text = fig.text(left + 0.022, 0.14, "", color=BLUE, fontsize=11)
        distal_text = fig.text(left + 0.135, 0.14, "", color=TEAL, fontsize=11)
        panels.append((outline, lines, sites, arrow, soma, distal, cursor, soma_text, distal_text, center))

    colorbar = fig.colorbar(
        plt.cm.ScalarMappable(norm, MEMBRANE_COLORS), cax=fig.add_axes([0.28, 0.080, 0.44, 0.015]),
        orientation="horizontal", ticks=[-limit_uV, 0, limit_uV],
    )
    colorbar.outline.set_edgecolor(GRID)
    colorbar.ax.tick_params(colors=MUTED, labelsize=8, length=2)
    colorbar.set_label("Active minus matched sham (µV) · shared scale", color=MUTED, fontsize=9)
    fig.text(0.056, 0.023, CREDIT, color=MUTED, fontsize=9)
    fig.text(0.944, 0.023, "x–z projection · measured steady cycles", color=MUTED, ha="right", fontsize=9)
    with _writer(fps).saving(fig, str(path), dpi=dpi) as writer:
        for label, scene in clips:
            frequency = scene[0][0]["frequency_hz"]
            amplitude = scene[0][0]["amplitude_v_per_m"]
            slow = frame_count / fps * frequency
            subtitle.set_text(
                f"{label}  ·  {frequency:g} Hz  ·  {amplitude:g} V/m peak  ·  {slow:g}× slowed"
            )
            waveform.set_ylim(-1.15 * amplitude, 1.15 * amplitude)
            field = scene[0][1]["cycle_field_v_per_m"]
            field_line.set_data(np.linspace(0.0, 1.0, len(field) + 1), np.r_[field, field[0]])
            for panel, (_, data) in zip(panels, scene):
                outline, lines, sites, _, soma, distal, *_ = panel
                center = data["xyz_um"][data["site_indices"][0]]
                sites.set_offsets((data["xyz_um"][data["site_indices"][[0, 2]]] - center)[:, [0, 2]])
                paths = _depth_projection(data["lines_um"], center)
                outline.set_segments(paths)
                lines.set_segments(paths)
                voltage = data["cycle_delta_uV"][data["site_indices"][[0, 2]]]
                phase = np.arange(voltage.shape[1] + 1) / voltage.shape[1]
                soma.set_data(phase, np.r_[voltage[0], voltage[0, 0]])
                distal.set_data(phase, np.r_[voltage[1], voltage[1, 0]])
            for frame in range(frame_count):
                phase = frame / frame_count
                field_cursor.set_xdata([phase, phase])
                for panel, (row, data) in zip(panels, scene):
                    _, lines, _, arrow, _, _, cursor, soma_text, distal_text, center = panel
                    sampled = int(phase * data["cycle_delta_uV"].shape[1])
                    delta = data["cycle_delta_uV"][:, sampled]
                    lines.set_array(delta[data["line_indices"]])
                    field = data["cycle_field_v_per_m"][sampled]
                    vector = np.asarray(row["field_direction_xyz"])[[0, 2]] * field / amplitude
                    arrow.set_positions(center - vector * 145, center + vector * 145)
                    arrow.set_visible(abs(field) > 0.005)
                    cursor.set_xdata([phase, phase])
                    soma_text.set_text(f"Soma {delta[data['site_indices'][0]]:+.1f} µV")
                    distal_text.set_text(f"Distal {delta[data['site_indices'][2]]:+.1f} µV")
                writer.grab_frame(facecolor=BACKGROUND)
    plt.close(fig)


def network_movie(result, path):
    fig, axes = plt.subplots(2, 1, figsize=(12.8, 7.2), sharex=True, layout="constrained")
    for model, (label, color) in MODELS.items():
        data = _network_data(result, model)
        times = data["time_ms"]
        axes[0].plot(times, (data["active_dipole_nA_um"] - data["sham_dipole_nA_um"])[2],
                     color=color, label=label, lw=1.5)
        axes[1].plot(times, (data["active_lfp_mV"] - data["sham_lfp_mV"])[0] * 1e6,
                     color=color, label=label, lw=1.5)
    cursors = []
    for axis in axes:
        axis.axvline(250, ls=":", color=MUTED, label="Field onset")
        axis.grid(alpha=0.55)
        cursors.append(axis.axvline(150, color=INK, lw=1.0))
    axes[0].set(ylabel="Δ depth dipole (nA·µm)", xlim=(150, 650))
    axes[1].set(ylabel="Δ local potential (nV)", xlabel="Simulation time (ms)")
    title = "Four-cell circuits under the same field"
    _figure_heading(fig, title, "Active minus matched sham · 0.2 V/m peak · 10 Hz · 12× slowed", title_size=20)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.055, 0.806),
               ncols=4, frameon=False, borderaxespad=0)
    with _writer(24, title).saving(fig, str(path), dpi=100) as writer:
        for instant in np.linspace(150, 650, 144, endpoint=False):
            for cursor in cursors:
                cursor.set_xdata([instant, instant])
            writer.grab_frame()
    plt.close(fig)


def _gif_preview(video, output, *, seconds):
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-t", str(seconds), "-i", str(video),
        "-vf", "fps=12,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse",
        "-loop", "0", str(output),
    ], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--figures-only", action="store_true")
    parser.add_argument("--network-movie", action="store_true")
    options = parser.parse_args()
    result = options.results
    output = options.output or result / "deliverables"
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((result / "isolated_summary.json").read_text())
    records = summary["conditions"]
    style()
    plt.rcParams["pdf.fonttype"] = 42
    polarization_figure(result, output, records)
    direction_figure(output, records)
    frequency_figures(output, records)
    sag_figure(result, output)
    has_network = all((result / "network" / f"network-{model}.npz").exists() for model in MODELS)
    if has_network:
        network_figure(result, output)
    browser_data(result, output, summary)
    if not options.figures_only:
        shared = ("Shared anatomical +z", 10, None)
        direction = [(f"Field angle {angle}° from apical axis", 10, angle) for angle in (0, 45, 90, 135, 180)]
        frequencies = [("Shared anatomical +z", frequency, None) for frequency in (2, 40, 80)]
        full = output / "same_field_different_neurons.mp4"
        full_scenes = _movie_inputs(result, records, [shared, *direction, *frequencies])
        short_scenes = _movie_inputs(result, records, [shared, direction[2], frequencies[1]])
        limit_uV = _movie_voltage_limit(full_scenes)
        movie(full, full_scenes, dpi=120, limit_uV=limit_uV)
        movie(output / "same_field_short.mp4", short_scenes, dpi=80, limit_uV=limit_uV)
        _gif_preview(full, output / "same_field_preview.gif", seconds=4)
        if options.network_movie and has_network:
            network = output / "four_cell_network_response.mp4"
            network_movie(result, network)
            _gif_preview(network, output / "four_cell_network_preview.gif", seconds=6)
    print(f"Wrote figures and data to {output}")


if __name__ == "__main__":
    main()
