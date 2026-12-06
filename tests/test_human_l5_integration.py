"""Regression checks for shared cortical simulation and field analysis."""

import unittest

from lfpykit.eegmegcalc import FourSphereVolumeConductor
import numpy as np
from omegaconf import OmegaConf

from env.models.neuron.env_online import CIRCUIT_BUILDERS
from env.models.neuron.extracellular_online import OnlineExtracellularController
from examples.human_l5_field_response.analysis import ROOT, SITES, cosine_summary, harmonic_fit, protocol
from setup.circuits.HumanL5.assets import checkout_path, mechanism_hashes, model_directory
from setup.circuits.HumanL5.circuit import PUBLISHED_COUNTS, population_counts


class HumanL5ConfigurationTests(unittest.TestCase):
    def test_shared_registry_and_population_presets(self):
        self.assertEqual(set(CIRCUIT_BUILDERS), {"hl23net", "hl5net"})
        cfg = OmegaConf.create({"env": OmegaConf.load(ROOT / "configs/env/hl5net.yaml"),
                                "experiment": {"debug": False}})
        self.assertEqual(population_counts(cfg), PUBLISHED_COUNTS)
        self.assertEqual(sum(population_counts(cfg).values()), 1000)
        cfg.experiment.debug = True
        self.assertEqual(list(population_counts(cfg).values()), [1, 1, 1, 1])
        cfg.env.circuit.population_sizes = {"PYR": 4, "PV": 2, "SST": 2, "VIP": 1}
        self.assertEqual(sum(population_counts(cfg).values()), 9)
        cfg.env.circuit.population_sizes.PYR = 0
        with self.assertRaisesRegex(ValueError, "positive integers"):
            population_counts(cfg)

    def test_layer5_four_sphere_has_radial_and_tangential_orientation(self):
        eeg = OmegaConf.load(ROOT / "configs/env/hl5net.yaml").eeg
        np.testing.assert_array_equal(eeg.source_position_um, [0, 0, 77200])
        head = FourSphereVolumeConductor(np.asarray(eeg.locations),
                                         eeg.foursphereheadmodel.radii, eeg.foursphereheadmodel.sigmas)
        signal_v = head.get_dipole_potential(np.eye(3), np.asarray(eeg.source_position_um)) * 1e-3
        self.assertEqual(signal_v.shape, (1, 3))
        self.assertGreater(signal_v[0, 2], 0)
        np.testing.assert_allclose(signal_v[0, :2], 0, atol=1e-18)


class ScientificAnalysisTests(unittest.TestCase):
    def test_uniform_field_uses_negative_spatial_gradient_in_mv(self):
        positions = np.array([[0.0, 0.0, -500.0], [0.0, 0.0, 500.0]])
        response = OnlineExtracellularController.uniform_field_potential_mV(
            midpoints_um=positions, field_v_per_m=np.array([0.2]), field_direction=[0, 0, 1],
        )
        np.testing.assert_allclose(response.ravel(), [0.1, -0.1], rtol=0, atol=1e-15)

    def test_harmonic_lag_and_direction_projection(self):
        frequency = 10
        times = np.arange(600, 1100, 0.25)
        phase = 2 * np.pi * frequency * (times - 100 - 0.025) / 1000
        measured = 2.0 + 5.0 * np.sin(phase - np.pi / 6)
        fit = harmonic_fit(times, measured, frequency, onset_ms=100, dt_ms=0.025)
        self.assertAlmostEqual(abs(fit), 5)
        self.assertAlmostEqual(-np.angle(fit, deg=True), 30)
        rows = []
        for angle in (0, 45, 90, 135, 180):
            rad = np.deg2rad(angle)
            response = 2 * np.cos(rad) + 1j * np.sin(rad)
            rows.append({"angle_deg": angle, "sites": {
                site: {"phasor_uV": [response.real, response.imag]} for site in SITES
            }})
        metrics = cosine_summary(rows)["soma"]
        self.assertGreater(metrics["axial_cosine_relative_rms"], 0.1)
        self.assertLess(metrics["planar_projection_relative_rms"], 1e-12)


@unittest.skipUnless(checkout_path().is_dir(), "Install the pinned Human L5 model for integration tests.")
class ExternalModelTests(unittest.TestCase):
    def test_asset_integrity_and_repeated_builds(self):
        from examples.human_l5_field_response.network import episode

        self.assertEqual(len(mechanism_hashes(model_directory())), 17)
        for model in ("l5-younger", "l23", "l5-older", "l5-younger"):
            data, metadata = episode(model, protocol(), [(2.0, None)], background=True)
            self.assertEqual(len(data["time_ms"]), 80)
            self.assertGreater(metadata["release_rng_count"], 0)
            self.assertEqual(data["dipole_nA_um"].shape, (3, 80))
            self.assertEqual(data["lfp_mV"].shape, (1, 80))
            self.assertEqual(data["eeg_v"].shape, (1, 80))

    def test_configured_synapse_is_initialized_and_delivers_its_event(self):
        from examples.human_l5_field_response.network import episode

        settings = protocol()
        sham, _ = episode("l5-younger", settings, [(8.0, None)])
        active, _ = episode("l5-younger", settings, [(8.0, None)],
                            synaptic_drive=(np.array([2.0]), 0.001))
        before = sham["time_ms"] <= 2.0
        np.testing.assert_array_equal(sham["dipole_nA_um"][:, before], active["dipole_nA_um"][:, before])
        self.assertGreater(np.max(np.abs(sham["dipole_nA_um"] - active["dipole_nA_um"])), 0.01)


if __name__ == "__main__":
    unittest.main()
