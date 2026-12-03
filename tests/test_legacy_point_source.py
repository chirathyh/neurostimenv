"""Preserve the point-source configuration used by existing simulations."""

from types import SimpleNamespace
import unittest

import numpy as np

from env.models.neuron.extracellular import ExtracellularModels
from utils.utils import prep_stim_seq


class LegacyPointSourceTests(unittest.TestCase):
    def test_default_electrode_location_follows_legacy_network_position(self):
        position_um = [1.0, -2.0, 78_200.0]
        electrode_params = SimpleNamespace(r=20.0, n=50, sigma=0.3, method="pointsource")
        args = SimpleNamespace(
            env=SimpleNamespace(
                network=SimpleNamespace(position=position_um),
                simulation=SimpleNamespace(obs_win_len=100.0),
                ts=SimpleNamespace(type="pulse", electrodeParameters=electrode_params),
            ),
        )
        legacy = ExtracellularModels(args)
        online_position_um = [-10.0, 0.0, 0.0]
        online = ExtracellularModels(args, point_source_position_um=online_position_um)
        for models, expected in (
            (legacy, position_um),
            (online, online_position_um),
        ):
            np.testing.assert_array_equal(
                np.r_[models.electrode.x, models.electrode.y, models.electrode.z],
                expected,
            )
        self.assertIs(legacy.get_probes()[0], legacy.electrode)
        self.assertEqual(
            list(online.get_online_probes().values()), [online.current_dipole_moment]
        )

    def test_legacy_pulse_uses_milliamps_and_biphasic_current(self):
        current_nA, time_ms = prep_stim_seq(
            [[2e-6, 10.0]], step_size=100.0, steps=1, dt=0.125
        )
        np.testing.assert_array_equal(time_ms, np.arange(0.0, 100.0, 0.125))
        np.testing.assert_array_equal(
            current_nA, np.r_[0.0, np.full(400, 2.0), np.full(399, -2.0)]
        )


if __name__ == "__main__":
    unittest.main()
