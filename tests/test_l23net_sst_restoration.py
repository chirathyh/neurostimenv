"""Regression tests for the restoration timing, pilot inference and PBS release."""

import copy
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.l23net_analysis import dose_response_protocol as dose
from experiments.l23net_analysis import sst_restoration_protocol as p
from experiments.l23net_analysis.analyze_l23net_sst_restoration import summarize, verify_delivery
from experiments.l23net_analysis.nci import submit_l23net_sst_restoration as submit
from experiments.l23net_analysis.replay_validation import canonical_json_sha256


def delivery_report():
    path = 'HL23SST:HL23PYR'
    tonic = {pop: {'somatic': .001, 'basal': .001} for pop in ('HL23SST', 'HL23PV', 'HL23VIP')}
    tonic['HL23PYR'] = {'apical': .001}
    targets = {f'tonic/{pop}/{section}': {'mdd': g, 'reference': 1.1 * g, 'count': 4}
               for pop, groups in tonic.items() for section, g in groups.items()}
    targets[f'synapse/{path}'] = {'mdd': .006, 'reference': .01, 'count': 6}
    n = sum(group['count'] for group in targets.values())
    return {'build_audit': {'expected_parameters': {'connected_pairs': [path], 'synaptic_gmax': {path: .006},
                                                     'tonic_g_s_per_cm2': tonic},
                            'restoration_targets': targets, 'by_rank': [{'checked_synaptic_groups': {path: 6}}]},
            'windows': [{'assigned_extracellular_peak_mV': 0.}],
            'window_protocol': {'conductance_updates': [{'time_ms': time, 'fraction': value, 'verified_parameters': n}
                                                       for time, value in p.schedule(*dose.TIMING_MS[3:])],
                                'archived_replay_checked_before_restoration': True, 'final_mdd_parameter_count': n,
                                'restoration_protocol_sha256': canonical_json_sha256(p.PROTOCOL),
                                'max_field_v_per_m': 0., 'nonzero_field_samples': 0, 'tissue_coupling_observed': False}}


def response_rows(effects):
    return [{'seed': job['seed'], 'history': job['history'], 'rate_safe': True,
             'masked_alpha_log10_benefit': {'plateau': effects[job['history']-1], 'late': .06, 'washout': 0.},
             'full_band_log10_benefit': dict.fromkeys(('theta', 'alpha', 'low_beta'), .05),
             'plateau_reference_benefit': .1, 'washout_reference_benefit': .0, 'shift_alignment': .2}
            for job in p.jobs()]


class SSTRestorationTests(unittest.TestCase):
    def test_ramp_updates_at_fixed_step_left_boundaries(self):
        schedule = np.array(p.schedule(*dose.TIMING_MS[3:]))
        self.assertEqual(schedule.shape, (40, 2))
        np.testing.assert_array_equal(schedule[[0, 19, 20, 39], 0], [28050, 29000, 49050, 50000])
        np.testing.assert_allclose(schedule[:, 0] / .025, np.round(schedule[:, 0] / .025), rtol=0, atol=1e-9)
        self.assertTrue(np.all(np.diff(schedule[:20, 1]) > 0))
        self.assertTrue(np.all(np.diff(schedule[19:, 1]) < 0))
        np.testing.assert_array_equal(schedule[[19, 39], 1], [1., 0.])

    def test_expected_group_coverage_and_recovery_are_required(self):
        report = delivery_report()
        verify_delivery(report)
        changed = copy.deepcopy(report)
        changed['window_protocol']['conductance_updates'].pop()
        with self.assertRaisesRegex(ValueError, 'conductance ramp'):
            verify_delivery(changed)
        changed = copy.deepcopy(report)
        changed['build_audit']['restoration_targets'].pop('tonic/HL23PYR/apical')
        with self.assertRaisesRegex(ValueError, 'target groups'):
            verify_delivery(changed)
        report['windows'][0]['assigned_extracellular_peak_mV'] = .01
        with self.assertRaisesRegex(ValueError, 'zero applied field'):
            verify_delivery(report)

    def test_inference_averages_histories_and_keeps_reference_checks(self):
        rows = response_rows((.06, .08))
        analysis = summarize(rows)
        primary = analysis['primary']
        self.assertEqual(primary['n_structures'], 4)
        self.assertEqual(primary['permutation_draws'], 16)
        self.assertAlmostEqual(primary['mean'], .07)
        self.assertEqual(primary['positive_in_both_histories'], 4)
        self.assertTrue(analysis['supports_mechanism_followup'])
        for row in rows:
            row['plateau_reference_benefit'] = -.2
        self.assertFalse(summarize(rows)['supports_mechanism_followup'])
        self.assertFalse(summarize(response_rows((.18, -.01)))['primary']['supports_acute_alpha_reachability'])
        with self.assertRaisesRegex(ValueError, 'both histories'):
            summarize(rows[:-1])

    def test_allocates_all_eight_to_fa32_at_supplied_balances(self):
        jobs = p.jobs()
        allocation = submit.allocate_projects(jobs, {'fa32': 22.68, 'ny83': 116.99})
        self.assertEqual(p.SEEDS, (8711, 8713, 8715, 8717))
        self.assertEqual([job['project'] for job in allocation], ['fa32']*8)
        self.assertAlmostEqual(len(allocation)*dose.RESERVATION_KSU, 19.968)
        fallback = submit.allocate_projects(jobs, {'fa32': 17.5, 'ny83': 116.99})
        self.assertEqual([job['project'] for job in fallback], ['fa32']*7 + ['ny83'])
        command = submit.worker_command(Path('/test'), fallback[-1], 'abc')
        self.assertEqual(command[command.index('-P')+1], 'ny83')
        self.assertNotIn('-W', command)
        self.assertIn('storage=gdata/ny83', command[command.index('-l')+1])

    def test_canary_release_checks_technical_status_only(self):
        jobs = p.jobs()
        jobs[0].update(job_id='123.gadi-pbs', submission_attempted=True, project='fa32')
        manifest = {'jobs': jobs, 'submission_status': 'canary_submitted', 'commit': 'abc'}
        with (patch.object(p, 'check_manifest', return_value=(manifest, {}, {})),
              patch.object(p, 'reference_rates', return_value={}),
              patch('experiments.l23net_analysis.analyze_l23net_sst_restoration.audit_job') as audit):
            audit.side_effect = FileNotFoundError('PBS epilogue incomplete')
            with self.assertRaisesRegex(ValueError, 'awaiting a technical pass'):
                submit.validate_canary(Path('/test'), {})
            audit.side_effect = None
            audit.return_value = ({'plateau_reference_benefit': -.2}, {'exit_status': 0})
            self.assertEqual(submit.validate_canary(Path('/test'), {})[1], {'exit_status': 0})
            jobs[1]['submission_attempted'] = True
            with self.assertRaisesRegex(ValueError, 'no earlier attempts'):
                submit.validate_canary(Path('/test'), {})

    def test_failed_dispatch_records_previous_id_and_submission_attempt(self):
        jobs = submit.allocate_projects(p.jobs(), {'fa32': 22.68})
        manifest = {'jobs': jobs, 'commit': 'abc'}
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            with patch.object(submit.subprocess, 'check_output', side_effect=[
                    '123.gadi-pbs', subprocess.CalledProcessError(1, 'qsub')]):
                with self.assertRaises(subprocess.CalledProcessError):
                    submit.dispatch(folder, manifest, 0, 2)
            saved = json.loads((folder / 'submission.json').read_text())
            self.assertEqual(saved['submission_status'], 'partial_failure')
            self.assertEqual(saved['jobs'][0]['job_id'], '123.gadi-pbs')
            self.assertTrue(saved['jobs'][1]['submission_attempted'])
            self.assertFalse(saved['jobs'][2].get('submission_attempted'))


if __name__ == '__main__':
    unittest.main()
