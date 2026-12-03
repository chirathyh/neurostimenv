"""Render the four-cell experiment from recorded voltage, dipole and field data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
import numpy as np

from examples.ball_and_stick.render import (
    BACKGROUND, BLUE, CORAL, FPS, GRID, INK, MUTED, SURFACE, TEAL,
    MLPDrawing, add_logo, movie_writer, style, weight_limit,
)


CELL_COLORS = {"PYR": "#456a91", "PV": "#b34a52", "SST": "#11776a", "VIP": "#805fa7"}
CELL_LABELS = {"PYR": "Pyramidal", "PV": "PV interneuron", "SST": "SST interneuron", "VIP": "VIP interneuron"}
ELECTRODE = "#b57818"


def cortical_surface(fsaverage: Path) -> tuple[np.ndarray, tuple[float, float]]:
    """Render the local fsaverage left pial surface with middle frontal regions shaded."""
    from nibabel.freesurfer import read_annot, read_geometry
    import pyvista as pv

    points, faces = read_geometry(fsaverage / "surf/lh.pial")
    labels, _, names = read_annot(fsaverage / "label/lh.aparc.annot")
    region = np.isin(labels, [names.index(name) for name in (b"rostralmiddlefrontal", b"caudalmiddlefrontal")])
    packed = np.column_stack((np.full(len(faces), 3), faces)).ravel()
    mesh = pv.PolyData(points, packed)
    colors = np.tile([162, 182, 203], (len(points), 1)).astype(np.uint8)
    colors[region] = [73, 176, 159]
    mesh.point_data["cortex_rgb"] = colors
    focus = (points.max(axis=0) + points.min(axis=0)) / 2
    plot = pv.Plotter(off_screen=True, window_size=(1100, 810))
    plot.set_background(BACKGROUND)
    plot.add_mesh(mesh, scalars="cortex_rgb", rgb=True, smooth_shading=True,
                  ambient=0.23, diffuse=0.72, specular=0.18, specular_power=16)
    plot.camera_position = (focus + [-230, 6, 10], focus, (0, 0, 1))
    plot.enable_parallel_projection()
    plot.camera.parallel_scale = 82
    plot.show(auto_close=False, interactive=False)
    image = plot.screenshot(transparent_background=True, return_img=True)
    surface_patch = points[region]
    core = surface_patch[np.abs(surface_patch[:, 1] - np.median(surface_patch[:, 1])) < 9]
    anchor = core[int(np.argmin(core[:, 0]))]
    plot.renderer.SetWorldPoint(*anchor, 1.0)
    plot.renderer.WorldToDisplay()
    x, y, _ = plot.renderer.GetDisplayPoint()
    ys, xs = np.where(image[:, :, 3] > 0)
    cropped = image[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    marker = ((x - xs.min()) / cropped.shape[1], (y - (image.shape[0] - ys.max())) / cropped.shape[0])
    plot.close()
    return cropped, marker


def projection(geometry: dict, name: str, *, centered: bool = False) -> tuple[np.ndarray, np.ndarray]:
    soma = geometry[f"{name}_soma_um"][[0, 2]]
    branch = geometry[f"{name}_branch"]
    segments = geometry[f"{name}_segments_um"][~np.char.startswith(branch, "axon")][:, :, [0, 2]]
    return (segments - soma, np.zeros(2)) if centered else (segments, soma)


def draw_branches(axis, paths, color, *, width=0.65) -> None:
    axis.add_collection(LineCollection(paths, linewidths=width, colors=to_rgba(color, 0.84)))


def draw_scale(axis, origin, length: int) -> None:
    x, y = origin
    axis.plot([x, x + length], [y, y], color=MUTED, linewidth=1.3)
    axis.text(x + length / 2, y, f"{length} µm", ha="center", va="top", fontsize=8, color=MUTED)


class CircuitPicture:
    """Cache the static branches so animating the measured soma voltages stays cheap."""

    def __init__(self, geometry: dict):
        self.somas = np.array([projection(geometry, name)[1] for name in CELL_COLORS])
        self.probe = geometry["virtual_electrode_um"][[0, 2]]
        paths = {name: projection(geometry, name)[0] for name in CELL_COLORS}
        points = np.vstack([path.reshape(-1, 2) for path in paths.values()] + [self.probe[None]])
        low, high = points.min(axis=0) - [35, 70], points.max(axis=0) + [45, 55]
        self.bounds = (low[0], high[0], low[1], high[1])
        width, height = high - low
        figure = Figure(figsize=(9 * width / max(width, height), 9 * height / max(width, height)), dpi=145)
        canvas = FigureCanvasAgg(figure)
        figure.patch.set_alpha(0)
        axis = figure.add_axes([0, 0, 1, 1])
        axis.set_xlim(low[0], high[0])
        axis.set_ylim(low[1], high[1])
        axis.set_axis_off()
        for name, path in paths.items():
            draw_branches(axis, path, CELL_COLORS[name], width=1.35)
        canvas.draw()
        self.image = np.asarray(canvas.buffer_rgba()).copy()

    def draw(self, axis, *, scale_bar=False, detail=False):
        left, right, bottom, top = self.bounds
        axis.imshow(self.image, extent=self.bounds, aspect="equal")
        colors = list(CELL_COLORS.values())
        dots = axis.scatter(*self.somas.T, s=30, c=colors, edgecolors=SURFACE, linewidths=0.8, zorder=3)
        axis.scatter(*self.probe, marker="D", s=43, color=ELECTRODE,
                     edgecolors=SURFACE, linewidths=0.8, zorder=4)
        axis.annotate("Virtual probe", xy=self.probe, xytext=(self.probe[0] + 65, self.probe[1] + 85),
                      fontsize=8.5, color=ELECTRODE, ha="left",
                      arrowprops={"arrowstyle": "-", "color": ELECTRODE, "lw": 0.8})
        if scale_bar:
            draw_scale(axis, (left + 30, bottom + (top - bottom) * 0.055), 200)
        if detail:
            sites = np.vstack((self.somas, self.probe))
            depth = np.ptp(sites[:, 1])
            bottom = max(bottom, sites[:, 1].min() - 0.19 * depth)
            top = min(top, sites[:, 1].max() + 0.27 * depth)
        axis.set(xlim=(left, right), ylim=(bottom, top))
        axis.set_axis_off()
        return dots

    def mark_depth_dipole(self, axis):
        """Group the four source cells and indicate the direction of the dipole component."""
        width = self.bounds[1] - self.bounds[0]
        x = self.somas[:, 0].min() - 0.055 * width
        low, high = self.somas[:, 1].min(), self.somas[:, 1].max()
        pad = 0.075 * (high - low)
        low, high = low - pad, high + pad
        cap = 0.034 * width
        axis.plot([x + cap, x, x, x + cap], [low, low, high, high],
                  color=TEAL, lw=1.25, zorder=4)
        depth_x = x - 0.067 * width
        axis.annotate("", xy=(depth_x, high), xytext=(depth_x, low), zorder=4,
                      arrowprops={"arrowstyle": "-|>", "color": TEAL, "lw": 1.1})
        axis.text(depth_x, high + pad * 0.32, "z", color=TEAL, ha="center", fontsize=8, weight="bold")
        axis.annotate("Circuit dipole\nAll four cells", xy=(x, (low + high) / 2),
                      xytext=(-0.61, 0.30), textcoords="axes fraction", annotation_clip=False,
                      color=TEAL, fontsize=9, weight="bold", va="center",
                      arrowprops={"arrowstyle": "-", "color": TEAL, "lw": 0.9})


def cell_legend(fig, *, y=0.10, x=0.09, spacing=0.15):
    for index, name in enumerate(CELL_COLORS):
        fig.text(x + spacing * index, y, f"●  {name}", color=CELL_COLORS[name], weight="bold", fontsize=9)


def cortex_overview(output: Path, picture: CircuitPicture,
                    cortex: tuple[np.ndarray, tuple[float, float]]) -> Path:
    brain, marker = cortex
    fig = plt.figure(figsize=(13.6, 7.6), dpi=130)
    add_logo(fig)
    fig.text(0.053, 0.912, "From cortex to a four-cell microcircuit", color=INK, weight="bold", fontsize=24)
    fig.text(0.054, 0.856, "Human cortical layer 2/3  ·  four reconstructed morphologies", color=MUTED, fontsize=11)
    brain_axis = fig.add_axes([0.038, 0.174, 0.45, 0.637])
    brain_axis.imshow(brain, extent=(0, 1, 0, 1), aspect=brain.shape[0] / brain.shape[1])
    brain_axis.set_axis_off()
    brain_axis.scatter(*marker, s=160, facecolors="none", edgecolors=SURFACE, linewidths=1.9, zorder=3)
    brain_axis.annotate("Dorsolateral prefrontal cortex", xy=marker, xytext=(0.025, -0.055),
                        textcoords="axes fraction", fontsize=10, weight="bold", color=INK,
                        arrowprops={"arrowstyle": "-", "color": TEAL, "lw": 1.15})
    target_axis = fig.add_axes([0.53, 0.187, 0.42, 0.604])
    picture.draw(target_axis, scale_bar=True)
    fig.canvas.draw()
    point = fig.transFigure.inverted().transform(brain_axis.transData.transform(marker))
    for stop in (0.255, 0.72):
        fig.add_artist(Line2D([point[0], 0.54], [point[1], stop], transform=fig.transFigure,
                             lw=1.05, ls=(0, (4, 4)), color=TEAL, alpha=0.50, zorder=0))
    fig.text(0.054, 0.106, "Approximate DLPFC context · FreeSurfer fsaverage left pial surface",
             color=MUTED, fontsize=8.5)
    cell_legend(fig, x=0.586, spacing=0.082, y=0.105)
    context_path = output / "cortex_to_circuit.png"
    fig.savefig(context_path, dpi=150)
    plt.close(fig)
    return context_path


def morphology_plate(output: Path, geometry: dict) -> Path:
    fig = plt.figure(figsize=(13.6, 7.6), dpi=130)
    add_logo(fig)
    fig.text(0.055, 0.912, "Four cell types at a common scale", weight="bold", fontsize=24)
    fig.text(0.056, 0.858, "Soma and dendrites from the loaded L23Net models", color=MUTED, fontsize=11)
    cells = [projection(geometry, name, centered=True) for name in CELL_COLORS]
    bounds = np.vstack([paths.reshape(-1, 2) for paths, _ in cells])
    low, high = bounds.min(axis=0) - [22, 60], bounds.max(axis=0) + [22, 25]
    for index, ((name, color), (paths, soma)) in enumerate(zip(CELL_COLORS.items(), cells)):
        left = 0.051 + 0.229 * index
        axis = fig.add_axes([left, 0.176, 0.21, 0.575])
        draw_branches(axis, paths, color, width=0.96)
        axis.scatter(*soma, s=42, color=color, edgecolors=SURFACE, linewidths=0.7, zorder=3)
        axis.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect="equal")
        axis.set_axis_off()
        if index == 0:
            draw_scale(axis, (low[0] + 20, low[1] + 20), 200)
        fig.text(left + 0.105, 0.781, CELL_LABELS[name], fontsize=14,
                 weight="bold", color=color, ha="center")
    fig.text(0.056, 0.087, "Configured motif  ·  PYR excites PV and SST  ·  PV and SST inhibit PYR  ·  VIP inhibits SST",
             color=MUTED, fontsize=9.5)
    morphology_path = output / "morphology_plate.png"
    fig.savefig(morphology_path, dpi=150)
    plt.close(fig)
    return morphology_path


def dlpfc_inset(fig, cortex: tuple[np.ndarray, tuple[float, float]]):
    brain, marker = cortex
    inset = fig.add_axes([0.650, 0.624, 0.112, 0.114], zorder=3)
    inset.imshow(brain, extent=(0, 1, 0, 1), aspect=brain.shape[0] / brain.shape[1])
    inset.scatter(*marker, s=22, facecolors="none", edgecolors=SURFACE, linewidths=0.95)
    inset.text(0.5, -0.045, "DLPFC context", transform=inset.transAxes, ha="center", va="top",
               fontsize=8, color=INK, clip_on=False)
    inset.set_axis_off()
    return inset


def read_trial(data: dict, record: dict) -> dict[str, np.ndarray]:
    key = record["trace"]
    trace = {name: data[f"{key}_{name}"] for name in (
        "time_ms", "dipole_nA_um", "electrode_uV", "field_v_per_m", "soma_mV", "afferent_ms",
    )}
    trace["time_ms"] = trace["time_ms"] - record["started_ms"]
    trace["afferent_ms"] = trace["afferent_ms"] - record["started_ms"]
    resting = (trace["time_ms"] > 100) & (trace["time_ms"] <= 300)
    for signal in ("dipole_nA_um", "electrode_uV"):
        trace[signal] = trace[signal] - np.mean(trace[signal][resting])
    # Fit the most recent two cycles so the replay reveals no future samples.
    phase = 2 * np.pi * trace["time_ms"] / 100
    sine, cosine = np.sin(phase), np.cos(phase)
    window = np.full(200, 2 / 200)
    dipole = trace["dipole_nA_um"]
    fitted = np.full(dipole.shape, np.nan)
    fitted[199:] = (np.convolve(dipole * sine, window, mode="valid") * sine[199:] +
                    np.convolve(dipole * cosine, window, mode="valid") * cosine[199:])
    trace["fitted_nA_um"] = fitted
    return trace


def signal_axis(axis, label, limit, *, time_labels=False):
    axis.set(xlim=(0, 800), ylim=(-limit, limit), ylabel=label)
    axis.set_xticks([0, 200, 400, 600, 800])
    axis.tick_params(labelbottom=time_labels, labelsize=8.5)
    axis.axvspan(300, 700, color=BLUE, alpha=0.075, linewidth=0)
    axis.axvspan(400, 600, color=TEAL, alpha=0.08, linewidth=0)
    axis.axhline(0, color=GRID, linestyle="--", linewidth=0.75)
    axis.grid(True, linewidth=0.55)
    return axis.axvline(0, color=INK, linewidth=0.75, alpha=0.6, zorder=5)


def write_intro(writer, axis, plate_paths):
    axis.set_visible(True)
    panel = axis.imshow(plt.imread(plate_paths[0]), extent=(0, 1, 0, 1), aspect="auto")
    axis.set(xlim=(0, 1), ylim=(0, 1))
    if len(plate_paths) == 2:
        for _ in range(round(2.8 * FPS)):
            writer.grab_frame()
        for step in np.linspace(0, 1, round(0.8 * FPS)):
            amount = step * step * (3 - 2 * step)
            axis.set_xlim(0.50 * amount, 1.0 - 0.02 * amount)
            axis.set_ylim(0.18 * amount, 1.0 - 0.33 * amount)
            writer.grab_frame()
        panel.set_data(plt.imread(plate_paths[1]))
        axis.set(xlim=(0, 1), ylim=(0, 1))
    for _ in range(round(2.9 * FPS)):
        writer.grab_frame()
    axis.set_visible(False)


def write_outcome(writer, fig, result: dict) -> None:
    axis = fig.add_axes([0, 0, 1, 1], zorder=20)
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.set_axis_off()
    axis.add_patch(Rectangle((0, 0), 1, 1, color=BACKGROUND, linewidth=0))
    axis.text(0.07, 0.758, "Held-out disturbances", fontsize=30, weight="bold")
    axis.text(0.071, 0.674, f"Mean 10 Hz dipole amplitude  ·  {result['held_out_count']} matched inputs",
              fontsize=12, color=MUTED)
    for x, policy, label, color in ((0.071, "sham", "Sham", CORAL), (0.503, "learned", "Frozen MLP", TEAL)):
        value = result["metrics"][policy]["mean_residual_nA_um"]
        axis.text(x, 0.476, label, fontsize=14, color=color, weight="bold")
        axis.text(x, 0.312, f"{value:.3f} nA·µm", fontsize=38, color=color, weight="bold")
    axis.text(0.072, 0.163, "One four-cell circuit  ·  controlled subthreshold synaptic drive",
              fontsize=10.5, color=MUTED)
    for _ in range(round(3.1 * FPS)):
        writer.grab_frame()
    axis.remove()


def render_movies(output: Path, result: dict, data: dict, picture: CircuitPicture, plates: list[Path],
                  cortex: tuple[np.ndarray, tuple[float, float]] | None) -> None:
    training = [record for record in result["training"] if "trace" in record]
    held = result["evaluation"]["learned"][:4]
    training_clips = [("Early online training", row, None) for row in training[:2]]
    training_clips += [("Late online training", row, None) for row in training[-2:]]
    held_clips = [("Held-out test · frozen MLP", row, result["evaluation"]["sham"][row["index"]]) for row in held]
    clips = training_clips + held_clips
    traces = {row["trace"]: read_trial(data, row) for _, policy, sham in clips
              for row in (policy, sham) if row is not None}
    dipole_lim = 1.20 * max(np.nanmax(np.abs(trace["fitted_nA_um"])) for trace in traces.values())
    electrode_lim = 1200 * max(np.max(np.abs(trace["electrode_uV"])) for trace in traces.values())

    fig = plt.figure(figsize=(13.6, 7.6), dpi=100)
    add_logo(fig)
    heading = fig.text(0.054, 0.945, "Learning to correct a cortical rhythm", fontsize=22, weight="bold")
    detail = fig.text(0.056, 0.895, "", fontsize=10.5, color=MUTED)
    banner = fig.add_axes([0.055, 0.779, 0.891, 0.075])
    banner.set(xlim=(0, 1), ylim=(0, 1))
    banner.set_axis_off()
    banner.add_patch(Rectangle((0, 0), 1, 1, facecolor=SURFACE, linewidth=0))
    banner.text(0.019, 0.75, "Circuit Disturbance Type", va="center", fontsize=9, weight="bold", color=MUTED)
    disturbance = banner.text(0.019, 0.32, "", va="center", fontsize=16, weight="bold")
    stimulus = banner.text(0.145, 0.32, "", va="center", fontsize=10, color=MUTED)
    banner.text(0.305, 0.75, "Goal target", va="center", fontsize=9, weight="bold", color=MUTED)
    banner.text(0.305, 0.32, "0 nA·µm at 10 Hz", va="center", fontsize=13, weight="bold", color=TEAL)
    banner.text(0.548, 0.75, "Rhythmic synaptic input to the circuit (10 Hz)",
                va="center", fontsize=9.5, color=MUTED)
    for divider in (0.282, 0.519):
        banner.plot([divider, divider], [0.16, 0.84], color=GRID, lw=0.65)
    (input_line,) = banner.plot([], [], color=BLUE, lw=1.8)
    banner.plot([0.548, 0.976], [0.22, 0.22], color=GRID, lw=0.65)

    p_axis = fig.add_axes([0.087, 0.484, 0.506, 0.236])
    e_axis = fig.add_axes([0.087, 0.293, 0.506, 0.126])
    lfp_axis = fig.add_axes([0.087, 0.166, 0.506, 0.082])
    p_axis.set_title("MLP input and target (a 10 Hz depth dipole)", loc="left", fontsize=11, pad=8, color=TEAL)
    e_axis.set_title("MLP action (Uniform electric field)", loc="left", fontsize=10, pad=7, color=BLUE)
    lfp_axis.set_title("Virtual probe voltage (Extra)", loc="left", fontsize=9, pad=5, color=ELECTRODE)
    cursors = [signal_axis(axis, label, limit, time_labels=i == 2) for i, (axis, label, limit) in enumerate((
        (p_axis, "nA·µm", dipole_lim), (e_axis, "V/m", 0.46), (lfp_axis, "Δ nV", electrode_lim),
    ))]
    e_axis.set_yticks([-0.4, 0, 0.4])
    lfp_axis.set_xlabel("Time within decision (ms)", fontsize=9)
    (dipole_line,) = p_axis.plot([], [], color=TEAL, lw=2.1, label="MLP response")
    (sham_line,) = p_axis.plot([], [], color=CORAL, lw=1.7, ls="--", label="Sham response")
    (electrode_line,) = lfp_axis.plot([], [], color=ELECTRODE, lw=1.6)
    (field_line,) = e_axis.plot([], [], color=BLUE, lw=1.5)
    p_axis.legend(handles=[dipole_line], loc="upper right", fontsize=8, frameon=False)
    for midpoint, label in ((150, "OBSERVE"), (500, "ACTION"), (750, "RECOVER")):
        p_axis.text(midpoint, 0.055, label, transform=p_axis.get_xaxis_transform(),
                    fontsize=7.5, ha="center", color=MUTED)
    fit_status = p_axis.text(0.031, 0.82, "Collecting two cycles for the dipole fit",
                             transform=p_axis.transAxes, fontsize=8.5, color=MUTED)
    target_band = p_axis.fill_between([400, 600], -0.1 * result["field_response_scale_nA_um"],
                                      0.1 * result["field_response_scale_nA_um"], color=TEAL, alpha=0.10)

    circuit_axis = fig.add_axes([0.648, 0.485, 0.316, 0.26])
    fig.text(0.654, 0.755, "Circuit detail and virtual probe", fontsize=10.5, weight="bold")
    dots = picture.draw(circuit_axis, detail=True)
    picture.mark_depth_dipole(circuit_axis)
    cortex_locator = dlpfc_inset(fig, cortex) if cortex is not None else None
    if cortex_locator is not None:
        cortex_locator.set_visible(False)
    cell_legend(fig, x=0.665, y=0.475, spacing=0.073)
    fig.text(0.666, 0.452, "Soma marker size follows voltage change", fontsize=8, color=MUTED)
    mlp = MLPDrawing(fig.add_axes([0.646, 0.074, 0.313, 0.363]),
                     weight_limit([row for _, row, _ in clips]), result["action_labels"],
                     signal_label="dipole", label_io=True,
                     fit_caption="The measured dipole is encoded with sine and cosine\n"
                                 "coefficients to capture the rhythm’s size and timing.")
    readout = fig.text(0.087, 0.077, "", color=INK, weight="bold", fontsize=10)
    note = fig.text(0.087, 0.036, "", color=MUTED, fontsize=9)
    intro = fig.add_axes([0, 0, 1, 1], zorder=30)
    intro.set_axis_off()

    def update(row, trace, sham, sham_trace, label, cursor):
        sample = int(np.clip(np.searchsorted(trace["time_ms"], cursor, side="right") - 1, 0, 799))
        through = slice(0, sample + 1)
        time = trace["time_ms"][through]
        dipole_line.set_data(time, trace["fitted_nA_um"][through])
        fit_status.set_visible(cursor < 200.0)
        if sham_trace is None:
            sham_line.set_data([], [])
        else:
            sham_line.set_data(time, sham_trace["fitted_nA_um"][through])
        electrode_line.set_data(time, 1000 * trace["electrode_uV"][through])
        field_line.set_data(time, trace["field_v_per_m"][through])
        for line in cursors:
            line.set_xdata([cursor, cursor])
        observed, finished = cursor >= 300, cursor >= 700
        mlp.update(row, observed, finished and sham is None)
        scale = result["field_response_scale_nA_um"]
        near = finished and row["residual_nA_um"] <= 0.1 * scale
        target_band.set_alpha(0.32 if near else 0.08)
        soma_delta = np.abs(trace["soma_mV"][sample] - trace["soma_mV"][0])
        dots.set_sizes(22 + 38 * np.minimum(soma_delta / 0.25, 1.0))
        dose = result["doses_v_per_m"][row["action"]]
        action = result["action_labels"][row["action"]]
        action_text = f"{action}  ·  {dose:g} V/m"
        if finished:
            residual = f"Residual  {row['residual_nA_um']:.3f} nA·µm"
            readout.set_text(residual if sham is None else
                             f"MLP  {row['residual_nA_um']:.3f}   /   Sham  {sham['residual_nA_um']:.3f} nA·µm")
            note.set_text(f"{action_text}  ·  {'Near target' if near else 'Outcome measured'}")
        elif observed:
            readout.set_text(f"Observed  {row['probe_nA_um']:.3f} nA·µm")
            note.set_text(f"{'Exploring' if row['exploration'] else 'Selected'}  ·  {action_text}")
        else:
            readout.set_text("Measuring the dipole")
            note.set_text("Field off during observation")
        readout.set_color(TEAL if near else INK)
        detail.set_text(f"{label}   /   decision {row['index'] + 1}")

    def write_clips(writer, sequence):
        for label, row, sham in sequence:
            trace = traces[row["trace"]]
            sham_trace = traces[sham["trace"]] if sham is not None else None
            context = result["contexts"][row["context"]]
            accent = BLUE if row["context"] % 2 else TEAL
            disturbance.set_text(context)
            disturbance.set_color(accent)
            stimulus.set_text("Opposite timing" if row["context"] % 2 else "Reference timing")
            events = trace["afferent_ms"][:3]
            # Every case uses the same time and weight scale here.
            height = 0.28 * row["afferent_weight_uS"] / result["nominal_large_input_uS"]
            ticks_x = 0.548 + 0.428 * events / 300
            input_line.set_data(np.repeat(ticks_x, 3), np.tile([0.22, 0.22 + height, np.nan], len(events)))
            input_line.set_color(accent)
            update(row, trace, sham, sham_trace, label, 0.0)
            for _ in range(round(0.45 * FPS)):
                writer.grab_frame()
            for cursor in np.linspace(0, 800, round(2.9 * FPS) + 1)[1:]:
                update(row, trace, sham, sham_trace, label, cursor)
                writer.grab_frame()
            for _ in range(round(0.9 * FPS)):
                writer.grab_frame()

    writer = movie_writer()
    with writer.saving(fig, str(output / "four_cell_learning.mp4"), dpi=100):
        write_intro(writer, intro, plates)
        write_clips(writer, training_clips)

    heading.set_text("Learning to modulate a cortical rhythm")
    p_axis.legend(handles=[dipole_line, sham_line], loc="upper right", fontsize=8, frameon=False, ncols=2)
    if cortex_locator is not None:
        cortex_locator.set_visible(True)
    writer = movie_writer()
    with writer.saving(fig, str(output / "four_cell_held_out.mp4"), dpi=100):
        write_clips(writer, held_clips)
        write_outcome(writer, fig, result)

    fig.savefig(output / "control_preview.png", dpi=145)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_directory", type=Path)
    parser.add_argument("--fsaverage", type=Path, help="Local FreeSurfer template for the optional cortical overview.")
    parser.add_argument("--anatomy-only", action="store_true")
    args = parser.parse_args()
    output = args.experiment_directory
    style()
    with np.load(output / "replay_traces.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    picture = CircuitPicture(data)
    cortex = None
    plates = []
    if args.fsaverage is not None:
        for filename in ("surf/lh.pial", "label/lh.aparc.annot"):
            if not (args.fsaverage / filename).is_file():
                parser.error(f"The fsaverage template is missing {filename}.")
        cortex = cortical_surface(args.fsaverage)
        plates.append(cortex_overview(output, picture, cortex))
    plates.append(morphology_plate(output, data))
    if not args.anatomy_only:
        result = json.loads((output / "experiment.json").read_text())
        render_movies(output, result, data, picture, plates, cortex)
    print(f"Saved four-cell anatomy and requested replay to {output}.", flush=True)


if __name__ == "__main__":
    main()
