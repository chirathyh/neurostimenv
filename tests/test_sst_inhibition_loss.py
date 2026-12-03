"""env.simulation.sst_inhibition_loss in the shared L23Net loader (legacy and online paths).

Checks, on the full conductance/tonic tables returned by load_circuit_params():
  * setting omitted and 0.4 reproduce the original hard-coded MDD model exactly (bit for bit),
  * 0.0 with MDD=True reproduces the Healthy (MDD=False) configuration exactly,
  * invalid values (outside [0, 1], non-finite, non-numeric) raise ValueError, with MDD on or off.

Run from the repository root:  python -m unittest tests.test_sst_inhibition_loss
"""

import copy
import math
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
from mpi4py import MPI
from omegaconf import OmegaConf

from setup.circuits.L23Net.utils import get_sst_inhibition_loss, load_circuit_params

_MISSING = object()


def _args(mdd, loss=_MISSING):
    simulation = SimpleNamespace(MDD=mdd)
    if loss is not _MISSING:
        simulation.sst_inhibition_loss = loss
    return SimpleNamespace(
        experiment=SimpleNamespace(debug=False),
        env=SimpleNamespace(simulation=simulation,
                            debug_n_neurons={'PYR': 1, 'SST': 1, 'PV': 1, 'VIP': 1}),
    )


def _load(mdd, loss=_MISSING):
    mpi_var = {'COMM': MPI.COMM_WORLD, 'RANK': 0}
    circuit_params, stimuli, cell_names, _, _ = load_circuit_params(
        _args(mdd, loss), mpi_var, np.random.RandomState(0))
    return circuit_params, stimuli, cell_names


def _original_mdd(healthy_params, cell_names):
    """Frozen copy of the hard-coded MDD block before the parameter was introduced."""
    circuit_params = copy.deepcopy(healthy_params)
    reduce_inhibition = 0.4
    for pre in cell_names:
        for post in cell_names:
            if 'SST' in pre:
                circuit_params["syn_params"][pre+post]["gmax"] = circuit_params["syn_cond"].at[pre, post]*0.6
    for post in cell_names:
        if 'PYR' in post:
            circuit_params['SING_CELL_PARAM'].at['apic_tonic', post] = circuit_params['SING_CELL_PARAM'].at['apic_tonic', post]*0.6
            circuit_params['SING_CELL_PARAM'].at["drug_apic_tonic", post] = circuit_params['SING_CELL_PARAM'].at["drug_apic_tonic", post]*0.6
        else:
            sst = 0
            total = 0
            for pre in cell_names:
                if 'SST' in pre:
                    sst += circuit_params["syn_cond"].at[pre, post]*circuit_params["n_cont"].at[pre, post]*circuit_params["conn_probs"].at[pre, post]
                    total += circuit_params["syn_cond"].at[pre, post]*circuit_params["n_cont"].at[pre, post]*circuit_params["conn_probs"].at[pre, post]
                elif 'PV' in pre or 'VIP' in pre:
                    total += circuit_params["syn_cond"].at[pre, post]*circuit_params["n_cont"].at[pre, post]*circuit_params["conn_probs"].at[pre, post]
            circuit_params['SING_CELL_PARAM'].at['norm_tonic', post] -= circuit_params['SING_CELL_PARAM'].at['norm_tonic', post]*sst/total*reduce_inhibition
    return circuit_params


class SstInhibitionLossTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.healthy, cls.healthy_stimuli, cls.cell_names = _load(mdd=False)
        cls.original_mdd = _original_mdd(cls.healthy, cls.cell_names)

    def assertCircuitEqual(self, actual, expected):
        # exact equality (no tolerance): conductances, tonic values and everything else in the tables
        self.assertEqual(actual["syn_params"], expected["syn_params"])
        self.assertEqual(actual["multi_syns"], expected["multi_syns"])
        for sheet in expected:
            if isinstance(expected[sheet], pd.DataFrame):
                pd.testing.assert_frame_equal(actual[sheet], expected[sheet], check_exact=True)

    def test_original_mdd_differs_from_healthy(self):
        # guards against a vacuous comparison
        self.assertNotEqual(self.original_mdd["syn_params"], self.healthy["syn_params"])

    def test_setting_omitted_reproduces_original_mdd(self):
        actual, stimuli, _ = _load(mdd=True)
        self.assertCircuitEqual(actual, self.original_mdd)
        self.assertEqual(repr(stimuli), repr(self.healthy_stimuli))

    def test_0_4_reproduces_original_mdd(self):
        actual, _, _ = _load(mdd=True, loss=0.4)
        self.assertCircuitEqual(actual, self.original_mdd)

    def test_0_0_reproduces_healthy(self):
        actual, _, _ = _load(mdd=True, loss=0.0)
        self.assertCircuitEqual(actual, self.healthy)

    def test_intermediate_value_scales_sst_conductances(self):
        actual, _, cell_names = _load(mdd=True, loss=0.2)
        for pre in cell_names:
            for post in cell_names:
                expected = self.healthy["syn_cond"].at[pre, post] * (0.8 if 'SST' in pre else 1.0)
                self.assertEqual(actual["syn_params"][pre+post]["gmax"], expected)

    def test_invalid_values_raise_value_error(self):
        for mdd in (True, False):
            for value in (-0.1, 1.2, 2.0, math.nan, math.inf, -math.inf, "abc", None, True):
                with self.subTest(mdd=mdd, value=value):
                    with self.assertRaises(ValueError):
                        _load(mdd=mdd, loss=value)

    def test_getter_accepts_config_objects(self):
        self.assertEqual(get_sst_inhibition_loss(OmegaConf.create({'MDD': True})), 0.4)
        self.assertEqual(get_sst_inhibition_loss(OmegaConf.create({'sst_inhibition_loss': 0.25})), 0.25)
        self.assertEqual(get_sst_inhibition_loss(SimpleNamespace(sst_inhibition_loss="0.1")), 0.1)
        self.assertEqual(get_sst_inhibition_loss(SimpleNamespace(sst_inhibition_loss=1)), 1.0)
        with self.assertRaises(ValueError):
            get_sst_inhibition_loss(OmegaConf.create({'sst_inhibition_loss': 1.2}))


if __name__ == '__main__':
    unittest.main()
