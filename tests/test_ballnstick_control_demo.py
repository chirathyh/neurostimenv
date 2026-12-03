"""Checks for the isolated-cell feedback example."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from examples.ball_and_stick.run import (
    BURN_MS,
    DT_MS,
    LOW_FIELD_V_PER_M,
    OMEGA_PER_MS,
    Bandit,
    OneCellEnv,
    Window,
    calibrate,
    phasor,
    run,
)


class BallAndStickControlDemoTests(unittest.TestCase):
    def test_voltage_fit_recovers_phase_and_ignores_the_dc_level(self):
        t = 31.25 + np.arange(1, 3201) * DT_MS
        phase = OMEGA_PER_MS * t
        voltage = -65.0 + 0.026 * np.sin(phase) - 0.037 * np.cos(phase)
        fit = phasor(Window(t, voltage, {}), 0)
        self.assertAlmostEqual(fit.real, 0.026, places=12)
        self.assertAlmostEqual(fit.imag, -0.037, places=12)

    def test_selected_output_moves_towards_observed_reward(self):
        model = Bandit(seed=32)
        observation = np.array([0.52, -0.25])
        action = 2
        before, _ = model.predict(observation)
        np.testing.assert_array_equal(before, np.zeros(3))
        old_output_weights = model.output_weights.copy()
        reward = -0.4
        model.update(observation, action, reward)
        after, _ = model.predict(observation)
        self.assertLess(abs(after[action] - reward), abs(before[action] - reward))
        np.testing.assert_array_equal(model.output_weights[:, :2], old_output_weights[:, :2])

    def test_continuation_returns_the_next_window_and_removes_field(self):
        with OneCellEnv(BURN_MS + 500) as cell:
            active = cell.step_online(0.0, 400.0, replay=True)
            recovery = cell.step_online(None, 100.0, replay=True)
            self.assertEqual(active.time_ms[0], BURN_MS + DT_MS)
            self.assertEqual(recovery.time_ms[0], active.time_ms[-1] + DT_MS)
            self.assertEqual(recovery.time_ms[-1], BURN_MS + 500)
            self.assertGreater(np.max(np.abs(active.replay["field_v_per_m"])), 0)
            self.assertEqual(np.max(np.abs(recovery.replay["field_v_per_m"])), 0)

    def test_phase_opportunity_reverses_and_small_inputs_favor_sham(self):
        calibration = calibrate()
        np.testing.assert_array_equal(
            np.argmin(calibration.residuals_uV, axis=1), [1, 2, 0, 0]
        )

    def test_low_dose_makes_both_small_disturbance_phases_controllable(self):
        calibration = calibrate(two_dose=True)
        np.testing.assert_array_equal(np.argmin(calibration.residuals_uV, axis=1), [1, 2, 3, 4])
        self.assertEqual(calibration.actions[3].amplitude_v_per_m, LOW_FIELD_V_PER_M)
        self.assertEqual(calibration.actions[4].amplitude_v_per_m, LOW_FIELD_V_PER_M)
        self.assertTrue(np.all(np.min(calibration.residuals_uV[2:], axis=1) < 1.0))


    def test_run_exports_matched_trials_and_recorded_replay(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            run(root, training_count=8, evaluation_count=4, seed=61)
            saved = json.loads((root / "experiment.json").read_text())
            self.assertEqual(len(saved["training"]), 8)
            reference = [row["drive_phase_rad"] for row in saved["evaluation"]["sham"]]
            for records in saved["evaluation"].values():
                self.assertEqual([row["drive_phase_rad"] for row in records], reference)
            with np.load(root / "replay_traces.npz") as replay:
                self.assertEqual(replay["learned_000_time_ms"].size, 800)
                self.assertEqual(np.max(np.abs(replay["sham_000_field_v_per_m"])), 0)

    def test_frozen_checkpoint_and_final_controller_share_the_held_out_inputs(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            result = run(Path(directory), training_count=8, evaluation_count=4, seed=61,
                         two_dose=True, checkpoint_count=4)
        early = result["checkpoint_weights"]["4"]
        self.assertEqual(early, result["training"][3]["weights_after"])
        self.assertEqual(result["trained_weights"], result["training"][-1]["weights_after"])
        self.assertEqual(len(early["output_bias"]), 5)
        for before, after in zip(result["evaluation"]["checkpoint"], result["evaluation"]["learned"]):
            self.assertEqual(before["drive_nA"], after["drive_nA"])
            self.assertEqual(before["drive_phase_rad"], after["drive_phase_rad"])
            features = np.asarray(before["observation"])
            hidden = np.tanh(features @ early["input_weights"] + early["hidden_bias"])
            scores = hidden @ early["output_weights"] + early["output_bias"]
            np.testing.assert_allclose(before["predicted_rewards"], scores)

if __name__ == "__main__":
    unittest.main()
