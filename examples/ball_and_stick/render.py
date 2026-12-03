"""Render the BallAndStick experiment's recorded trials and policy updates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np


LOGO = Path(__file__).resolve().parents[2] / "img" / "logo.png"
BACKGROUND = "#f6f9fc"
SURFACE = "#ffffff"
GRID = "#d2dfe9"
INK = "#193047"
MUTED = "#516577"
BLUE = "#456a91"
TEAL = "#11776a"
CORAL = "#b34a52"
BRAND_TEAL = "#4ac5b1"
BRAND_CORAL = "#f3787c"
NODE_FILL = "#ebf2f8"
MEMBRANE_COLORS = LinearSegmentedColormap.from_list("membrane", [BLUE, NODE_FILL, BRAND_CORAL])
ACTIVATION_COLORS = LinearSegmentedColormap.from_list("hidden", [BRAND_CORAL, NODE_FILL, BLUE])
FPS = 24
NEAR_TARGET_UV = 5.0
NEAR_TARGET_LABEL = f"Near target (≤{NEAR_TARGET_UV:g} µV)"


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "figure.facecolor": BACKGROUND,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "grid.color": GRID,
        "grid.alpha": 0.65,
        "savefig.facecolor": BACKGROUND,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def add_logo(fig) -> None:
    logo = plt.imread(LOGO)
    y, x = np.where(logo[:, :, 3] > 0)
    cropped = logo[y.min():y.max() + 1, x.min():x.max() + 1]
    axis = fig.add_axes([0.797, 0.900, 0.147, 0.061], zorder=21)
    axis.imshow(cropped)
    axis.set_axis_off()


class Replay:
    def __init__(self, directory: Path):
        self.directory = directory
        self.data = json.loads((directory / "experiment.json").read_text())
        with np.load(directory / "replay_traces.npz", allow_pickle=False) as archive:
            self.traces = {key: archive[key] for key in archive.files}
        self.timing = self.data["timing_ms"]
        self.stim_start = self.timing["probe"]
        self.reward_time = self.stim_start + self.timing["stim"]
        self.duration = self.reward_time + self.timing["recovery"]
        self.measure_start = self.stim_start + self.timing["ramp"]
        self.measure_stop = self.reward_time - self.timing["ramp"]
        self.target_uV = self.data["target_uV"]
        self.soma_index = self.data["geometry"]["soma_index"]
        self.rest = np.asarray(self.data["geometry"]["rest_mV"])
        self.voltage_limit = 1.1 * max(
            float(np.max(np.abs(array - self.rest))) * 1000
            for key, array in self.traces.items() if key.endswith("_membrane_mV")
        )
        self.soma_limit = 1.1 * max(
            float(np.max(np.abs(array[:, self.soma_index] - self.rest[self.soma_index]))) * 1000
            for key, array in self.traces.items() if key.endswith("_membrane_mV")
        )

    def samples(self, row: dict) -> dict:
        key = row["trace"]
        time = self.traces[f"{key}_time_ms"] - row["started_ms"]
        membrane = 1000 * (self.traces[f"{key}_membrane_mV"] - self.rest)
        return {
            "time": time,
            "membrane": membrane,
            "soma": membrane[:, self.soma_index],
            "field": self.traces[f"{key}_field_v_per_m"],
            "drive": self.traces[f"{key}_drive_nA"],
        }

    def action_label(self, row: dict) -> str:
        index = row["action"]
        if index == 0:
            return "Sham (off)"
        label = self.data["action_labels"][index]
        doses = self.data.get("action_amplitudes_v_per_m")
        return f"{label} · {doses[index]:.3g} V/m" if doses else label

    def field_on(self, row: dict, cursor: float) -> bool:
        return row["action"] != 0 and self.stim_start <= cursor < self.reward_time


class DisturbanceCue:
    """Introduce each recorded current on a common scale and label it during playback."""

    def __init__(self, fig, replay: Replay):
        self.replay = replay
        self.period_ms = 1000 / replay.data["frequency_hz"]
        self.drive_scale = 1.1 * replay.data["calibration"]["nominal_large_disturbance_nA"]
        banner = fig.add_axes([0.056, 0.768, 0.889, 0.087])
        self.card = fig.add_axes([0, 0, 1, 1], zorder=20)
        for axis, background in ((banner, SURFACE), (self.card, BACKGROUND)):
            axis.set(xlim=(0, 1), ylim=(0, 1))
            axis.set_axis_off()
            axis.add_patch(Rectangle((0, 0), 1, 1, color=background, linewidth=0, zorder=-1))
        self.label = banner.text(0.021, 0.50, "", va="center", fontsize=16, weight="bold")
        self.phase = banner.text(0.182, 0.50, "", va="center", fontsize=10, color=MUTED)
        banner.text(0.698, 0.50, "10 Hz input current", va="center", ha="right", fontsize=9, color=MUTED)
        banner.plot([0.72, 0.97], [0.50, 0.50], lw=0.8, color=GRID)
        (self.wave,) = banner.plot([], [], lw=1.8)

        self.card.text(0.082, 0.690, "NEXT DISTURBANCE", fontsize=13, color=MUTED, weight="bold")
        self.card_label = self.card.text(0.077, 0.485, "", fontsize=61, weight="bold")
        self.card_detail = self.card.text(0.082, 0.400, "", fontsize=15, color=MUTED)
        self.card.plot([0.55, 0.92], [0.53, 0.53], lw=1, color=GRID)
        (self.card_wave,) = self.card.plot([], [], lw=2.7)
        self.card.text(0.735, 0.336, "10 Hz input current  ·  same scale in every case",
                       ha="center", color=MUTED, fontsize=10)
        self.card.set_visible(False)

    def set_trial(self, row: dict, samples: dict) -> None:
        label = self.replay.data["contexts"][row["context"]]
        flipped = label.endswith("−")
        color = BLUE if flipped else TEAL
        phase = "Opposite phase" if flipped else "Reference phase"
        size = "Strong input" if label.startswith("Large") else "Weak input"
        self.label.set_text(label)
        self.label.set_color(color)
        self.phase.set_text(phase)
        self.card_label.set_text(label)
        self.card_label.set_color(color)
        self.card_detail.set_text(f"{size}  ·  {phase.lower()}")
        mask = samples["time"] <= 2 * self.period_ms
        cycle = samples["time"][mask] / (2 * self.period_ms)
        current = samples["drive"][mask] / self.drive_scale
        self.wave.set_data(0.72 + 0.25 * cycle, 0.50 + 0.32 * current)
        self.card_wave.set_data(0.55 + 0.37 * cycle, 0.53 + 0.13 * current)
        self.wave.set_color(color)
        self.card_wave.set_color(color)

    def write_intro(self, writer) -> None:
        self.card.set_position([0, 0, 1, 1])
        self.card.set_visible(True)
        for _ in range(round(0.90 * FPS)):
            writer.grab_frame()
        for offset in np.linspace(0, 1, round(0.25 * FPS) + 1)[1:]:
            self.card.set_position([-offset, 0, 1, 1])
            writer.grab_frame()
        self.card.set_visible(False)


class CellDrawing:
    """Display recorded voltage by segment along the actual morphology."""

    def __init__(self, axis, geometry: dict, limit: float, label: str):
        z = np.asarray(geometry["z_endpoints_um"])
        soma_index = geometry["soma_index"]
        self.other = np.arange(len(z)) != soma_index
        self.index = soma_index
        self.norm = TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit)
        self.palette = MEMBRANE_COLORS
        axis.set_xlim(-105, float(z.max()) + 45)
        axis.set_ylim(-1.4, 1.65)
        axis.set_axis_off()
        coords = np.stack((z[self.other], np.zeros_like(z[self.other])), axis=-1)
        outline = "#96aebf"
        axis.add_collection(LineCollection(coords, colors=outline, linewidths=8.6, capstyle="round"))
        self.line = LineCollection(coords, linewidths=7, capstyle="round", zorder=3)
        axis.add_collection(self.line)
        self.soma = axis.scatter([z[soma_index].mean()], [0], s=238, edgecolor=outline,
                                 linewidths=1, zorder=4)
        self.field = FancyArrowPatch(
            (290, 0.69), (720, 0.69), arrowstyle="-|>", mutation_scale=12,
            linewidth=1.8, color=CORAL,
        )
        axis.add_patch(self.field)
        axis.text(-95, 1.35, label, fontsize=10.5, weight="bold")
        axis.text(-12, -0.55, "Soma", color=MUTED, ha="center", fontsize=9)
        axis.text(495, -0.55, "Apical cable", color=MUTED, ha="center", fontsize=9)
        axis.plot([800, 1000], [-0.5, -0.5], color=MUTED, lw=1.2)
        axis.text(900, -0.9, "200 µm", color=MUTED, fontsize=8, ha="center")
        self.field_text = axis.text(505, 0.89, "", color=CORAL, ha="center", fontsize=8.5)
        axis.text(-95, -1.19, "Membrane shift", color=MUTED, fontsize=8)
        axis.text(270, -1.19, f"−{limit:.0f}", color=BLUE, fontsize=8)
        axis.text(440, -1.19, f"+{limit:.0f} µV", color=CORAL, fontsize=8)
        axis.text(1040, -1.19, "widths enlarged", color=MUTED, ha="right", fontsize=8)

    def update(self, membrane_uV: np.ndarray, field: float, active: bool):
        self.line.set_colors(self.palette(self.norm(membrane_uV[self.other])))
        self.soma.set_facecolors([self.palette(self.norm(membrane_uV[self.index]))])
        self.field.set_visible(abs(field) >= 0.006)
        length = min(1.0, abs(field) / 0.4) * 490
        direction = np.sign(field)
        self.field.set_positions((505 - direction * length / 2, 0.6),
                                 (505 + direction * length / 2, 0.6))
        self.field_text.set_text(f"Uniform field  {field:+.3f} V/m" if active else "Field off")


class MLPDrawing:
    def __init__(self, axis, weight_max: float, action_labels: list[str], signal_label: str = "voltage",
                 *, label_io: bool = False, fit_caption: str = "Sine and cosine encode the size and timing"):
        self.weight_max = weight_max
        self.signal_label = signal_label
        self.fit_caption = fit_caption
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_axis_off()
        axis.text(0.02, 0.985, "MLP controller", va="top", fontsize=11, fontweight="bold")
        input_heading = f"10 Hz {signal_label} fit"
        output_heading = "Action scores"
        if label_io:
            input_heading = f"Input: {input_heading}"
            output_heading = f"Output: {output_heading}"
        axis.text(0.18, 0.84, input_heading, ha="center", fontsize=8.5, color=MUTED)
        axis.text(0.49, 0.84, "8 hidden units", ha="center", fontsize=8.5, color=MUTED)
        axis.text(0.77, 0.84, output_heading, ha="center", fontsize=8.5, color=MUTED)
        inputs = [(0.24, 0.60), (0.24, 0.29)]
        hidden = [(0.48, y) for y in np.linspace(0.72, 0.17, 8)]
        outputs = [(0.71, y) for y in np.linspace(0.71, 0.21, len(action_labels))]
        self.layers = []
        for starts, ends in ((inputs, hidden), (hidden, outputs)):
            lines = []
            for x0, y0 in starts:
                for x1, y1 in ends:
                    (line,) = axis.plot([x0, x1], [y0, y1], color=GRID, lw=0.4, zorder=1)
                    lines.append(line)
            self.layers.append(lines)
        for group in (inputs, outputs):
            axis.scatter(*zip(*group), s=105, color=NODE_FILL, edgecolor=BLUE, linewidths=1, zorder=3)
        self.hidden = axis.scatter(
            *zip(*hidden), s=59, color=NODE_FILL, edgecolor=BLUE, linewidths=0.85, zorder=3,
        )
        self.selected = axis.scatter([], [], s=215, facecolors="none", edgecolors=TEAL,
                                     linewidths=1.8, zorder=4)
        self.outputs = np.asarray(outputs)
        self.input_labels = ("Sine", "Cosine")
        self.action_labels = ["Sham (off)", *action_labels[1:]]
        self.features = [
            axis.text(0.015, y, name, color=MUTED, fontsize=8, va="center")
            for (_, y), name in zip(inputs, self.input_labels)
        ]
        self.values = [
            axis.text(0.765, y, name, color=MUTED, fontsize=8, va="center")
            for (_, y), name in zip(outputs, self.action_labels)
        ]
        self.caption = axis.text(0.02, 0.02, "", color=MUTED, fontsize=8, va="bottom")

    def update(self, row: dict, observed: bool, updated: bool):
        weights = row["weights_after"] if updated else row["weights_before"]
        for name, lines in zip(("input_weights", "output_weights"), self.layers):
            for weight, line in zip(np.asarray(weights[name]).ravel(), lines):
                fraction = min(abs(weight) / self.weight_max, 1.0)
                line.set_alpha(0.11 + 0.63 * fraction)
                line.set_color(BLUE if weight >= 0 else CORAL)
                line.set_linewidth(0.32 + 1.8 * fraction)
        value = [] if not observed else [self.outputs[row["action"]]]
        self.selected.set_offsets(np.asarray(value).reshape(-1, 2))
        activation = np.asarray(row["hidden_activation"])
        predicted = row["predicted_rewards"]
        if updated:
            activation = np.tanh(
                np.asarray(row["observation"]) @ np.asarray(weights["input_weights"])
                + weights["hidden_bias"]
            )
            predicted = activation @ np.asarray(weights["output_weights"]) + weights["output_bias"]
        self.hidden.set_facecolors(
            ACTIVATION_COLORS((activation + 1) / 2 if observed else np.full(8, 0.5))
        )
        for name, text, feature in zip(self.input_labels, self.features, row["observation"]):
            text.set_text(f"{name} {feature:+.2f}" if observed else name)
        for name, text, value in zip(self.action_labels, self.values, predicted):
            text.set_text(f"{name} {value:+.2f}" if observed else name)
        if updated:
            caption = "Measured reward → weights updated"
        elif observed:
            caption = self.fit_caption
        else:
            caption = f"Waiting for the field-free {self.signal_label}"
        self.caption.set_text(caption)


def weight_limit(rows: list[dict]) -> float:
    return max(
        float(np.max(np.abs(row[snapshot][weights])))
        for row in rows for snapshot in ("weights_before", "weights_after")
        for weights in ("input_weights", "output_weights")
    )


def trace_axis(axis, replay: Replay, ylabel: str, bound: float):
    axis.set_xlim(0, replay.duration)
    axis.set_ylim(-bound, bound)
    axis.set_xticks(np.arange(0, replay.duration + 1, 200))
    axis.set_ylabel(ylabel, fontsize=9)
    axis.grid(True, linewidth=0.6)
    axis.axhline(0, lw=0.8, ls="--", color=MUTED, alpha=0.55)
    axis.axvspan(replay.stim_start, replay.reward_time, alpha=0.085, color=BLUE)
    axis.axvline(replay.stim_start, color=GRID, lw=1.2)
    axis.axvline(replay.reward_time, color=GRID, lw=1.2)
    return axis.axvline(0, color=INK, lw=0.95, alpha=0.85, zorder=6)


def voltage_guides(axis, replay: Replay):
    for midpoint, label in (
        (replay.stim_start / 2, "OBSERVE"),
        ((replay.stim_start + replay.reward_time) / 2, "ACTION WINDOW"),
        ((replay.reward_time + replay.duration) / 2, "RECOVER"),
    ):
        axis.text(midpoint, 0.96, label, transform=axis.get_xaxis_transform(),
                  color=MUTED, ha="center", va="top", fontsize=8)
    axis.axvspan(replay.measure_start, replay.measure_stop, alpha=0.055, color=BLUE)
    return axis.fill_between(
        [replay.measure_start, replay.measure_stop],
        replay.target_uV - NEAR_TARGET_UV, replay.target_uV + NEAR_TARGET_UV,
        color=BRAND_TEAL, alpha=0.16, linewidth=0,
    )


def near_target(row: dict, target_uV: float, measured: bool) -> bool:
    return measured and abs(row["residual_uV"] - target_uV) <= NEAR_TARGET_UV


def position(time: np.ndarray, cursor: float) -> int:
    return max(0, min(int(np.searchsorted(time, cursor, side="right")) - 1, len(time) - 1))


def movie_writer():
    return FFMpegWriter(
        fps=FPS, codec="libx264",
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "18",
                    "-preset", "veryfast", "-threads", "1"],
    )


def record_trial(writer, cue: DisturbanceCue, update, duration_ms: float, playback_s: float) -> None:
    update(0.0)
    cue.write_intro(writer)
    for cursor in np.linspace(0, duration_ms, round(playback_s * FPS) + 1)[1:]:
        update(cursor)
        writer.grab_frame()
    for _ in range(round(0.8 * FPS)):
        writer.grab_frame()


def render_learning(replay: Replay) -> None:
    train = [row for row in replay.data["training"] if "trace" in row]
    early = [("Online learning · early", row) for row in train[:4]]
    late = [("Online learning · late", row) for row in train[-4:]]
    held = [("Held-out test · frozen MLP", row) for row in replay.data["evaluation"]["learned"][:4]]
    clips = early + late + held
    fig = plt.figure(figsize=(13.6, 7.6), dpi=100)
    add_logo(fig)
    fig.text(0.056, 0.945, "An MLP learns to control one neuron", fontsize=22, weight="bold")
    detail = fig.text(0.057, 0.898, "", color=MUTED, fontsize=10.5)
    cue = DisturbanceCue(fig, replay)
    voltage = fig.add_axes([0.087, 0.425, 0.517, 0.289])
    field_axis = fig.add_axes([0.087, 0.216, 0.517, 0.156])
    cell_axis = fig.add_axes([0.653, 0.546, 0.311, 0.199])
    mlp_axis = fig.add_axes([0.655, 0.147, 0.300, 0.371])
    voltage.set_title("Voltage wobble at the soma", loc="left", fontsize=11, pad=10)
    cursor_voltage = trace_axis(voltage, replay, "Change from rest (µV)", replay.soma_limit)
    band = voltage_guides(voltage, replay)
    voltage.tick_params(labelbottom=False)
    cursor_field = trace_axis(field_axis, replay, "Field (V/m)", 0.46)
    field_axis.set_xlabel("Time within decision (ms)", labelpad=5)
    (response,) = voltage.plot([], [], color=BLUE, lw=2, zorder=3)
    (field_line,) = field_axis.plot([], [], color=CORAL, lw=1.7)
    view = CellDrawing(cell_axis, replay.data["geometry"], replay.voltage_limit,
                       "BallAndStick cell (simple biological neuron)")
    mlp = MLPDrawing(mlp_axis, weight_limit([row for _, row in clips]), replay.data["action_labels"])
    fig.text(0.088, 0.110, f"10 Hz target  {replay.target_uV:.1f} µV", weight="bold", fontsize=10)
    readout = fig.text(0.265, 0.110, "", weight="bold", fontsize=10)
    outcome = fig.text(0.088, 0.065, "", color=MUTED, fontsize=9.5)
    target_status = fig.text(0.449, 0.110, NEAR_TARGET_LABEL, color=TEAL, weight="bold", fontsize=9)

    def update(row, data, label, cursor):
        i = position(data["time"], cursor)
        x = data["time"][:i + 1]
        response.set_data(x, data["soma"][:i + 1])
        field_line.set_data(x, data["field"][:i + 1])
        cursor_voltage.set_xdata([cursor, cursor])
        cursor_field.set_xdata([cursor, cursor])
        observed = cursor >= replay.stim_start
        done = cursor >= replay.reward_time
        learning = label.startswith("Online learning")
        detail.set_text(f"{label}   /   decision {row['index'] + 1}")
        view.update(data["membrane"][i], data["field"][i], replay.field_on(row, cursor))
        mlp.update(row, observed, done and learning)
        close = near_target(row, replay.target_uV, done)
        target_status.set_visible(close)
        band.set_alpha(0.42 if close else 0.16)
        readout.set_color(TEAL if close else INK)
        if done:
            readout.set_text(f"Residual  {row['residual_uV']:.1f} µV")
            outcome.set_text(f"{replay.action_label(row)}   ·   reward {row['reward']:+.3f}")
        elif observed:
            readout.set_text(f"Before field  {row['probe_uV']:.1f} µV")
            note = "Exploring" if row["exploration"] else "Selected"
            outcome.set_text(f"{note}   ·   {replay.action_label(row)}")
        else:
            readout.set_text("Measuring")
            outcome.set_text("Collecting field-free voltage before choosing an action")

    writer = movie_writer()
    with writer.saving(fig, str(replay.directory / "learning_replay.mp4"), dpi=100):
        for label, row in clips:
            data = replay.samples(row)
            cue.set_trial(row, data)
            record_trial(writer, cue, lambda cursor: update(row, data, label, cursor),
                         replay.duration, playback_s=2.7)
    label, row = held[0]
    data = replay.samples(row)
    cue.set_trial(row, data)
    update(row, data, label, replay.duration)
    fig.savefig(replay.directory / "learning_preview.png", dpi=140)
    plt.close(fig)


def render_comparison(replay: Replay) -> None:
    learned_trials = replay.data["evaluation"]["learned"][:4]
    fixed_trials = replay.data["evaluation"]["fixed"][:4]
    fig = plt.figure(figsize=(13.6, 7.6), dpi=100)
    add_logo(fig)
    fig.text(0.055, 0.945, "Same disturbance, two controllers", fontsize=22, weight="bold")
    detail = fig.text(0.056, 0.898, "", color=MUTED, fontsize=10.5)
    cue = DisturbanceCue(fig, replay)
    learned_cell = CellDrawing(
        fig.add_axes([0.065, 0.556, 0.266, 0.180]), replay.data["geometry"],
        replay.voltage_limit, "Closed-loop MLP",
    )
    fixed_cell = CellDrawing(
        fig.add_axes([0.354, 0.556, 0.266, 0.180]), replay.data["geometry"],
        replay.voltage_limit, "Fixed-phase control (no feedback)",
    )
    mlp = MLPDrawing(fig.add_axes([0.649, 0.211, 0.308, 0.517]), weight_limit(learned_trials),
                     replay.data["action_labels"])
    voltage = fig.add_axes([0.088, 0.238, 0.522, 0.277])
    cursor_line = trace_axis(voltage, replay, "Change from rest (µV)", replay.soma_limit)
    band = voltage_guides(voltage, replay)
    voltage.set_xlabel("Time within decision (ms)", labelpad=4)
    (fixed_line,) = voltage.plot([], [], color=CORAL, lw=1.5, ls="--", zorder=4)
    (learning_line,) = voltage.plot([], [], color=TEAL, lw=2.1, zorder=3)
    voltage.legend(
        handles=[Line2D([0], [0], color=TEAL, label="Closed-loop MLP"),
                 Line2D([0], [0], color=CORAL, ls="--", label="Fixed phase")],
        loc="upper left", bbox_to_anchor=(0.0, -0.26), frameon=False, ncols=2,
        borderaxespad=0, fontsize=9,
    )
    fig.text(0.088, 0.113, f"10 Hz amplitude target  {replay.target_uV:.1f} µV",
             weight="bold", fontsize=10)
    results = [fig.text(x, 0.071, "", fontsize=11, weight="bold") for x in (0.088, 0.355)]
    notes = [fig.text(x, 0.040, "", fontsize=9) for x in (0.088, 0.355)]
    weak_note = fig.text(0.655, 0.130, "", color=MUTED, fontsize=9, va="top", linespacing=1.5)
    calibration = replay.data["calibration"]
    field_response = calibration.get("smallest_active_soma_amplitude_uV", calibration["field_only_soma_amplitude_uV"])

    def update(learned, fixed, left, right, cursor):
        i = position(left["time"], cursor)
        learning_line.set_data(left["time"][:i + 1], left["soma"][:i + 1])
        fixed_line.set_data(right["time"][:i + 1], right["soma"][:i + 1])
        cursor_line.set_xdata([cursor, cursor])
        learned_cell.update(left["membrane"][i], left["field"][i], replay.field_on(learned, cursor))
        fixed_cell.update(right["membrane"][i], right["field"][i], replay.field_on(fixed, cursor))
        observed = cursor >= replay.stim_start
        measured = cursor >= replay.reward_time
        mlp.update(learned, observed, updated=False)
        success = [near_target(row, replay.target_uV, measured) for row in (learned, fixed)]
        band.set_alpha(0.42 if any(success) else 0.16)
        if measured and learned["action"] == 0 and learned["probe_uV"] < field_response / 2:
            weak_note.set_text(f"The weakest active field alone produces about {field_response:.0f} µV.\n"
                               "Leaving it off avoids overcorrecting the weak input.")
        else:
            weak_note.set_text("")
        for row, close, label, score, note in zip(
            (learned, fixed), success, ("MLP", "FIXED"), results, notes,
        ):
            score.set_color(TEAL if close else INK)
            note.set_color(TEAL if close else MUTED)
            if measured:
                score.set_text(f"{label}  {row['residual_uV']:.1f} µV residual")
                action = replay.action_label(row)
                note.set_text(f"{action}  ·  {NEAR_TARGET_LABEL}" if close else action)
            elif observed:
                score.set_text(f"{label}  {replay.action_label(row)}")
                note.set_text("Measuring the residual")
            else:
                score.set_text(f"{label}  Field off")
                note.set_text("")

    writer = movie_writer()
    with writer.saving(fig, str(replay.directory / "matched_disturbances.mp4"), dpi=100):
        for index, (learned, fixed) in enumerate(zip(learned_trials, fixed_trials), start=1):
            left, right = replay.samples(learned), replay.samples(fixed)
            detail.set_text(f"Held-out case {index} of {len(learned_trials)}   /   MLP weights frozen")
            cue.set_trial(learned, left)
            record_trial(writer, cue, lambda cursor: update(learned, fixed, left, right, cursor),
                         replay.duration, playback_s=3.3)
    plt.close(fig)


def render_summary(replay: Replay) -> None:
    fig, (training, evaluation, contexts) = plt.subplots(
        1, 3, figsize=(14.2, 4.9), dpi=140, gridspec_kw={"width_ratios": [1.3, 1.1, 1]},
    )
    fig.subplots_adjust(left=0.068, right=0.971, bottom=0.19, top=0.76, wspace=0.55)
    add_logo(fig)
    fig.text(0.068, 0.914, "Learning to suppress a 10 Hz voltage oscillation",
             fontsize=19, weight="bold")
    fig.text(0.069, 0.843,
             f"One BallAndStick cell  /  {replay.data['training_decisions']} online decisions  /  "
             f"{replay.data['evaluation_decisions']} matched held-out disturbances",
             color=MUTED, fontsize=10)
    rows = replay.data["training"]
    amplitude = np.asarray([row["residual_uV"] for row in rows])
    trial = np.arange(1, len(rows) + 1)
    width = min(20, len(rows))
    training.scatter(trial, amplitude, color=BLUE, alpha=0.24, s=9, label="One decision")
    training.plot(trial[width - 1:], np.convolve(amplitude, np.ones(width) / width, "valid"),
                  color=BLUE, lw=2, label=f"{width}-decision mean")
    training.set_title("Training replay", loc="left", pad=11)
    training.set(xlabel="Decision", ylabel="Residual 10 Hz amplitude (µV)", ylim=(0, None))
    training.grid(True, linewidth=0.6)
    training.legend(frameon=False, loc="upper right", fontsize=7.5)

    labels = [
        ("learned", "Learned MLP"),
        ("calibrated", "Calibrated"),
        ("sham", "Sham / untrained"),
        ("fixed", "Fixed active"),
        ("random", "Random"),
    ]
    values = [replay.data["policies"][key]["mean_residual_uV"] for key, _ in labels]
    colors = [TEAL, BLUE, "#6a7d93", CORAL, "#6a7d93"]
    bars = evaluation.barh([label for _, label in labels], values, color=colors, height=0.54)
    evaluation.invert_yaxis()
    evaluation.set_xlim(0, max(values) * 1.26)
    evaluation.bar_label(bars, labels=[f"{uV:.1f}" for uV in values], padding=4, fontsize=8.5)
    evaluation.set_title("Held-out comparison", loc="left", pad=11)
    evaluation.set_xlabel("Mean residual (µV)")
    evaluation.grid(True, axis="x", linewidth=0.6)
    evaluation.set_axisbelow(True)

    choices = np.array([row["action_counts"] for row in replay.data["policies"]["learned"]["by_context"]])
    fraction = choices / choices.sum(axis=1, keepdims=True)
    density = LinearSegmentedColormap.from_list("choices", [NODE_FILL, BLUE])
    contexts.imshow(fraction, vmin=0, vmax=1, cmap=density, aspect="auto")
    contexts.set(xticks=np.arange(fraction.shape[1]), xticklabels=replay.data["action_labels"],
                 yticks=np.arange(fraction.shape[0]), yticklabels=replay.data["contexts"])
    contexts.tick_params(length=0, labelsize=8.5)
    for i, row in enumerate(fraction):
        for j, value in enumerate(row):
            contexts.text(j, i, f"{100 * value:.0f}%", ha="center", va="center",
                          color=BACKGROUND if value > 0.56 else MUTED, fontsize=9)
    contexts.set_title("What the MLP chose", loc="left", pad=11)
    contexts.set_xlabel("Action share by disturbance")
    fig.text(0.068, 0.061,
             "Ideal somatic voltage  /  0.4 V/m peak axial field  /  target 0 µV at 10 Hz",
             color=MUTED, fontsize=9)
    fig.savefig(replay.directory / "control_results.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_directory", type=Path)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    style()
    replay = Replay(args.experiment_directory)
    render_summary(replay)
    if not args.summary_only:
        render_learning(replay)
        print("Rendered learning_replay.mp4", flush=True)
        render_comparison(replay)
        print("Rendered matched_disturbances.mp4", flush=True)


if __name__ == "__main__":
    main()
