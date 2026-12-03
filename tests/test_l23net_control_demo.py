"""Regression checks for the four-cell demo's signal and fast field write."""

import unittest

from neuron import h
import numpy as np

from env.models.neuron.extracellular_online import OnlineExtracellularController
from examples.l23net_four_cell.run import LaptopField, OMEGA, during_field


class FourCellControlDemoTests(unittest.TestCase):
    def test_residual_uses_only_the_field_plateau(self):
        start = 1337.5
        relative = np.arange(1, 4001) * 0.1
        time = start + relative
        pz = 0.3 + 0.18 * np.sin(OMEGA * time) - 0.04 * np.cos(OMEGA * time)
        pz[(relative <= 100) | (relative > 300)] += 20
        fitted = during_field({"sample_times_ms": time, "t_start_ms": start, "depth_dipole": pz})
        self.assertAlmostEqual(fitted.real, 0.18, places=11)
        self.assertAlmostEqual(fitted.imag, -0.04, places=11)

    def test_bulk_field_write_matches_the_standard_controller(self):
        section = h.Section(name="four_cell_voltage_write")
        section.nseg = 3
        section.insert("extracellular")
        segments = list(section)
        standard = OnlineExtracellularController()
        demo = LaptopField()
        try:
            for expected in (np.array([0.002, -0.03, 0.014]), np.array([-0.004, 0.01, 0.0])):
                standard._write_segment_potentials(segments, expected)
                reference = [segment.e_extracellular for segment in segments]
                standard._write_segment_potentials(segments, np.zeros(3))
                demo._write_segment_potentials(segments, expected)
                np.testing.assert_array_equal([segment.e_extracellular for segment in segments], reference)
        finally:
            demo.targets.clear()
            h.delete_section(sec=section)


if __name__ == "__main__":
    unittest.main()
