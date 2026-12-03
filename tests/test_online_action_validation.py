"""Reject current units in the uniform-field API before advancing NEURON."""

from types import SimpleNamespace
import unittest

from mpi4py import MPI

from env.models.neuron.env_online import OnlineNeuronEnv


class OnlineActionValidationTests(unittest.TestCase):
    def test_uniform_field_requires_field_amplitude_units(self):
        env = object.__new__(OnlineNeuronEnv)
        env._closed = False
        self.addCleanup(setattr, env, "_closed", True)
        env.network = SimpleNamespace()
        env.rank = 0
        env.comm = MPI.COMM_SELF
        env.stimulation_parameterization = "uniform_field"
        with self.assertRaisesRegex(ValueError, "ac_amplitude_v_per_m"):
            env.step_online({"amplitude_mA": 0.2, "frequency_hz": 10.0})


if __name__ == "__main__":
    unittest.main()
