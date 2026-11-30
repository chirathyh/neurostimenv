"""Test the matched field-on screen, carrier control and quota routing."""

import copy
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.l23net_analysis import alpha_field_on_protocol as protocol
from experiments.l23net_analysis.analyze_l23net_alpha_field_on import matched_carrier_sham, sst_clock_ppc, summarize
from experiments.l23net_analysis.nci import submit_l23net_alpha_field_on as submitter


def scientific_rows(effects):
    return [{'seed': job['seed'], 'history': job['history'], 'rate_safe': True,
             'masked_alpha_sham_minus_dose_04': effects[job['history'] - 1],
             'masked_alpha_dose_02_minus_dose_04': .01,
             'wide_masked_alpha_sham_minus_dose_04': .03,
             'raw_alpha_carrier_matched_sham_minus_dose_04': .02,
             'band_log10_sham_minus_active': [0., .02, 0.],
             'benefit': .02, 'washout_benefit': 0., 'sst_clock_ppc': {'active_minus_sham': .003}}
            for job in protocol.jobs()]


class AlphaFieldOnTests(unittest.TestCase):
    def test_budget_prefers_fa32_then_ny83(self):
        jobs = protocol.jobs()
        self.assertEqual(len(jobs), 16)
        all_fa32 = submitter.allocate_projects(jobs, {'fa32': 52.72, 'ny83': 116.99})
        self.assertEqual({j['project'] for j in all_fa32}, {'fa32'})
        split = submitter.allocate_projects(jobs, {'fa32': 4.992, 'ny83': 116.99})
        self.assertEqual([j['project'] for j in split], ['fa32'] * 2 + ['ny83'] * 14)
        with self.assertRaisesRegex(ValueError, 'No jobs submitted'):
            submitter.allocate_projects(jobs, {'fa32': 2., 'ny83': 2.})

    def test_live_fallback_reads_only_the_projects_needed(self):
        with patch.object(submitter.subprocess, 'check_output', return_value='Avail: 52.72 KSU') as account:
            balances, _ = submitter.live_balances(16)
            self.assertEqual(balances, {'fa32': 52.72})
            account.assert_called_once_with(['nci_account', '-P', 'fa32'], text=True)
        with patch.object(submitter.subprocess, 'check_output', side_effect=['Avail: 3000 SU', 'Avail: 116.99 KSU']):
            balances, _ = submitter.live_balances(16)
            self.assertEqual(balances, {'fa32': 3., 'ny83': 116.99})

    def test_worker_project_and_dependency_follow_the_plan(self):
        jobs = submitter.allocate_projects(protocol.jobs(), {'fa32': 2.496, 'ny83': 116.99})
        jobs[0]['job_id'] = '12345.gadi-pbs'
        manifest = {'jobs': jobs, 'commit': 'frozen-commit', 'max_concurrent': 8}
        first = submitter.worker_command(Path('/example'), manifest, 0)
        ninth = submitter.worker_command(Path('/example'), manifest, 8)
        self.assertEqual(first[first.index('-P') + 1], 'fa32')
        self.assertEqual(ninth[ninth.index('-P') + 1], 'ny83')
        self.assertNotIn('-W', first)
        self.assertIn('depend=afterok:12345.gadi-pbs', ninth)
        self.assertIn('ALPHA_HISTORY=2', ninth[ninth.index('-v') + 1])

    def test_partial_submission_preserves_known_job_ids(self):
        jobs = [{**j, 'project': 'fa32'} for j in protocol.jobs()[:2]]
        manifest = {'jobs': jobs, 'commit': 'frozen-commit', 'max_concurrent': 1}
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(submitter.subprocess, 'check_output', side_effect=[
                '12345.gadi-pbs', subprocess.CalledProcessError(1, 'qsub')]):
                with self.assertRaises(subprocess.CalledProcessError):
                    submitter.submit_jobs(root, manifest)
            saved = json.loads((root / 'submission.json').read_text())
            self.assertEqual(saved['submission_status'], 'partial_failure')
            self.assertEqual(saved['jobs'][0]['job_id'], '12345.gadi-pbs')
            self.assertNotIn('job_id', saved['jobs'][1])

    def test_canary_submits_one_job_and_remainder_preserves_it(self):
        jobs = protocol.jobs()
        manifest = {'jobs': jobs, 'commit': 'frozen-commit', 'max_concurrent': 8}
        jobs[0]['project'] = 'fa32'
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(submitter.subprocess, 'check_output', return_value='100.gadi-pbs') as qsub:
                submitter.submit_jobs(root, manifest, stop=1)
                qsub.assert_called_once()
            saved = json.loads((root / 'submission.json').read_text())
            self.assertEqual(saved['submission_status'], 'canary_submitted')
            self.assertEqual(saved['jobs'][0]['job_id'], '100.gadi-pbs')
            self.assertFalse(any(j.get('submission_attempted') for j in saved['jobs'][1:]))
            for job in saved['jobs'][1:]:
                job['project'] = 'fa32'
            with patch.object(submitter.subprocess, 'check_output',
                              side_effect=[f'{n}.gadi-pbs' for n in range(101, 116)]) as qsub:
                submitter.submit_jobs(root, saved, first=1)
            self.assertEqual(qsub.call_count, 15)
            self.assertNotIn('-W', qsub.call_args_list[7].args[0])
            self.assertIn('depend=afterok:101.gadi-pbs', qsub.call_args_list[8].args[0])
            finished = json.loads((root / 'submission.json').read_text())
            self.assertEqual(finished['submission_status'], 'submitted')
            self.assertEqual({j['job_id'] for j in finished['jobs']}, {f'{n}.gadi-pbs' for n in range(100, 116)})

    def test_remaining_jobs_require_technical_canary_pass(self):
        jobs = protocol.jobs()
        first = jobs[0]
        first.update(job_id='100.gadi-pbs', project='fa32', submission_attempted=True)
        manifest = {'jobs': jobs, 'commit': 'frozen-commit', 'submission_status': 'canary_submitted'}
        with TemporaryDirectory() as folder, patch.object(protocol, 'check_manifest', return_value=(manifest, {}, {})):
            with self.assertRaisesRegex(ValueError, 'Canary is not technically complete'):
                submitter.verify_canary(Path(folder), {})
            jobs[1]['submission_attempted'] = True
            with self.assertRaisesRegex(ValueError, 'no previous attempts'):
                submitter.verify_canary(Path(folder), {})

    def test_screen_requires_replication_across_histories_and_all_pairs(self):
        rows = scientific_rows([.06, .08])
        result = summarize(rows)
        self.assertEqual(result['n_structures'], 8)
        self.assertEqual(result['n_histories'], 16)
        self.assertEqual(result['primary']['permutation_draws'], 256)
        self.assertTrue(result['primary']['supports_independent_confirmation'])
        self.assertAlmostEqual(result['primary']['mean'], .07)
        self.assertTrue(result['primary']['checks']['both_histories_positive'])
        failed = summarize(scientific_rows([.14, -.005]))['primary']
        self.assertTrue(failed['checks']['practical_mean'])
        self.assertFalse(failed['supports_independent_confirmation'])
        self.assertFalse(failed['checks']['each_history_mean_positive'])
        with self.assertRaisesRegex(ValueError, 'every structure and history'):
            summarize(rows[:-1])

    def test_replay_fails_when_spikes_or_background_differ(self):
        sham = {'replay_contract': {}, 'seed_manifest': {'experiment_seed': 8711}, 'structure': {},
                'build_audit': {'invariant_sha256': 'structure', 'background_history': {'history_seed': 34787111}},
                'window_protocol': {'prestimulation_eeg_dipole_sha256': 'prefix'},
                'windows': [{'spikes': {'sha256': str(i)}} for i in range(28)]}
        active = copy.deepcopy(sham)
        protocol.verify_replay(sham, active)
        active['windows'][27]['spikes']['sha256'] = 'other'
        with self.assertRaisesRegex(ValueError, 'prestimulation spikes'):
            protocol.verify_replay(sham, active)
        active = copy.deepcopy(sham)
        active['build_audit']['background_history']['history_seed'] += 1
        with self.assertRaisesRegex(ValueError, 'background_history'):
            protocol.verify_replay(sham, active)

    def test_synthetic_control_matches_both_quadratures_only(self):
        times = 29 + np.arange(1, 5001) / 250.
        phase = 2 * np.pi * 10 * (times - 28.)
        sham = 2e-9 * np.sin(2 * np.pi * 5 * times)
        tone = 3e-10 * np.cos(phase) - 4e-10 * np.sin(phase)
        off_carrier = 1e-9 * np.cos(2 * np.pi * 8 * times)
        synthetic, quadratures = matched_carrier_sham(times, sham, sham + tone + off_carrier)
        np.testing.assert_allclose(quadratures, [3e-10, -4e-10], atol=1e-20, rtol=0.)
        np.testing.assert_allclose(synthetic, sham + tone, atol=1e-20, rtol=0.)

    def test_sst_ppc_uses_shared_occupied_temporal_blocks(self):
        sham = {1: np.arange(0.025, 20, .05)}
        locked = {1: np.arange(20) + .025}
        result = sst_clock_ppc(sham, locked)
        self.assertEqual(result['paired_cells'], 1)
        self.assertAlmostEqual(result['active_minus_sham'], 1.)
        missing = sst_clock_ppc(sham, {1: np.array([.025])})
        self.assertEqual(missing, {'paired_cells': 0, 'active_minus_sham': None})


if __name__ == '__main__':
    unittest.main()
