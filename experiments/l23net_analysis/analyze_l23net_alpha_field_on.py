"""Analyze the complete paired field-on cohort and its archived controls."""

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import h5py
import numpy as np

from experiments.l23net_analysis import alpha_field_on_protocol as p
from experiments.l23net_analysis import dose_response_protocol as dose
from experiments.l23net_analysis import reference60_protocol as reference
from experiments.l23net_analysis import s0_protocol as s0
from experiments.l23net_analysis import s1_analysis as s1
from experiments.l23net_analysis import theta_frequency_protocol as theta
from experiments.l23net_analysis import analyze_l23net_theta_frequency as archived_analysis
from experiments.l23net_analysis.analyze_l23net_dose_response import read_spikes
from experiments.l23net_analysis.analyze_l23net_s2_pilot import contrast, inference
from experiments.l23net_analysis.r1_analysis import frozen_json, pbs_epilogue
from experiments.l23net_analysis.r1_protocol import save_json, sha256
from experiments.l23net_analysis.replay_validation import canonical_json_sha256

ALPHA = list(s0.BANDS).index('alpha')


def matched_carrier_sham(times_s, sham, active):
    """Match both carrier quadratures without changing the sham neural history."""
    phase = 2 * np.pi * p.FREQUENCY_HZ * (times_s - dose.TIMING_MS[3] / 1000.)
    design = np.column_stack((np.cos(phase), np.sin(phase)))
    difference = np.linalg.lstsq(design, active - sham, rcond=None)[0]
    return sham + design @ difference, difference.tolist()


def plateau_eeg(folder, dt_ms):
    with h5py.File(folder / p.TRACE, 'r') as h:
        end = round(1000. * dose.EPOCHS_S['plateau'][1] / dt_ms)
        times, values = s0.CausalEEG(dt_ms).append(h['eeg_v'][0, :end])
    bounds = dose.EPOCHS_S['plateau']
    return s0.epoch(times, times, *bounds), s0.epoch(times, values, *bounds)


def sst_clock_ppc(sham, active):
    """Equal-cell PPC difference using common occupied nonadjacent 1-second blocks."""
    count = dose.EPOCHS_S['plateau'][1] - dose.EPOCHS_S['plateau'][0]
    separated = np.abs(np.arange(count)[:, None] - np.arange(count)[None, :]) > 1
    effects = []
    for gid in sorted(sham.keys() & active.keys()):
        vectors, occupancy = [], []
        for times in (sham[gid], active[gid]):
            blocks = np.clip(np.ceil(times).astype(int) - 1, 0, count - 1)
            phases = np.exp(2j * np.pi * p.FREQUENCY_HZ * times)
            n = np.bincount(blocks, minlength=count)
            totals = (np.bincount(blocks, weights=phases.real, minlength=count) +
                      1j * np.bincount(blocks, weights=phases.imag, minlength=count))
            vectors.append(np.divide(totals, n, out=np.zeros_like(totals), where=n > 0))
            occupancy.append(n > 0)
        common = occupancy[0] & occupancy[1]
        keep = separated & common[:, None] & common[None, :]
        if keep.any():
            first, second = (np.outer(v, v.conj()).real[keep].mean() for v in vectors)
            effects.append(second - first)
    return {'paired_cells': len(effects), 'active_minus_sham': float(np.mean(effects)) if effects else None}


def analyze_pair(folder, job, source, gate, target):
    high = s1.audit_run(folder, gate)
    archived_analysis.audit_assignment(high, job)
    action = high['window_protocol']
    decision = action['decision']
    config = high['configuration']['analysis']
    timing = tuple(config[k] for k in ('duration_ms', 'window_ms', 'excluded_ms',
                                       'stim_start_ms', 'stim_stop_ms', 'ramp_ms'))
    if (config['history'] != job['history'] or timing != dose.TIMING_MS or
            action['alpha_protocol_sha256'] != canonical_json_sha256(p.PROTOCOL) or
            not action['archived_replay_checked_before_field'] or
            (decision['delivered_arm'], decision['amplitude_v_per_m'], decision['frequency_hz'],
             decision['field_direction'], decision['phase_rad_at_onset'], decision['decision_time_ms']) !=
            (p.ARM, p.AMPLITUDE, p.FREQUENCY_HZ, dose.DIRECTION, 0., dose.TIMING_MS[3]) or
            not decision['baseline_rates_safe'] or not decision['screen']['eligible'] or
            decision['qualification_screen_bypass'] or
            high['build']['population_counts'] != dose.POPULATIONS or
            high['completed_simulated_ms'] != dose.TIMING_MS[0]):
        raise ValueError('Completed trajectory differs from the audited field-on assignment')
    sham_path, sham = source['sham']
    low_path, low = source[p.ARM]
    for arm, (path, report) in source.items():
        audited, _, _ = archived_analysis.audit_run(path, gate)
        if audited != report:
            raise ValueError(f'Archived {arm} report changed during analysis')
        archived_analysis.audit_assignment(report, {**job, 'arm': arm})
    for report, path in ((high, folder), (low, low_path)):
        p.verify_replay(sham, report)
        s1.compare_prefix(sham_path, path, sham, report)
        if report['window_protocol']['decision']['screen'] != sham['window_protocol']['decision']['screen']:
            raise ValueError('Matched trajectories disagree on prestimulation eligibility')

    dt = high['replay_contract']['network']['dt_ms']
    t, baseline = plateau_eeg(sham_path, dt)
    low_t, low_eeg = plateau_eeg(low_path, dt)
    high_t, active = plateau_eeg(folder, dt)
    if not (np.array_equal(t, low_t) and np.array_equal(t, high_t)):
        raise ValueError('Matched plateau time grids differ')
    masked = [float(s0.log_powers(x, p.EXCLUSION_HZ)[ALPHA]) for x in (baseline, low_eeg, active)]
    wider = [float(s0.log_powers(x, p.WIDE_EXCLUSION_HZ)[ALPHA]) for x in (baseline, active)]
    synthetic, quadratures = matched_carrier_sham(t, baseline, active)
    synthetic_difference = float(s0.log_powers(synthetic)[ALPHA] - s0.log_powers(active)[ALPHA])
    mask_reference = target['targets']['fundamental_excluded_plateau']['alpha']['mean_log10'][ALPHA]
    sham_spikes = read_spikes(sham_path, sham)['HL23SST']
    active_spikes = read_spikes(folder, high)['HL23SST']
    row = contrast(job['seed'], sham, high, target)
    # The inherited contrast's excluded benefit uses a 14 Hz mask. Here the
    # documented reference distance remains the original full three-band view.
    row.pop('excluded_benefit')
    return {**row, 'history': job['history'], 'history_seed': job['history_seed'],
            'masked_alpha_log10_power': dict(zip(('sham', 'dose_02', 'dose_04'), masked)),
            'sham_masked_alpha_minus_reference_log10': masked[0] - mask_reference,
            'masked_alpha_sham_minus_dose_04': masked[0] - masked[2],
            'masked_alpha_dose_02_minus_dose_04': masked[1] - masked[2],
            'wide_masked_alpha_sham_minus_dose_04': wider[0] - wider[1],
            'raw_alpha_carrier_matched_sham_minus_dose_04': synthetic_difference,
            'active_minus_sham_carrier_cos_sin_v': quadratures,
            'sst_clock_ppc': sst_clock_ppc(sham_spikes, active_spikes)}


def summarize(rows):
    by_pair = {(r['seed'], r['history']): r for r in rows}
    expected = {(j['seed'], j['history']) for j in p.jobs()}
    if len(by_pair) != len(rows) or set(by_pair) != expected:
        raise ValueError('Inference requires one complete result for every structure and history')

    def effects(get):
        return np.array([[get(by_pair[s, h]) for h in theta.HISTORIES] for s in theta.SEEDS])

    def reduction(values):
        return archived_analysis.percent_reduction(inference(values.mean(axis=1)))

    masked = effects(lambda row: row['masked_alpha_sham_minus_dose_04'])
    primary = reduction(masked)
    rule = p.SCREEN
    repeat = int(np.sum((masked > 0).all(axis=1)))
    checks = {'practical_mean': primary['geometric_percent_reduction'] >= rule['minimum_reduction_percent'],
              'structure_consistency': primary['positive_structures'] >= rule['minimum_positive_structures'],
              'both_histories_positive': repeat >= rule['minimum_positive_in_both_histories'],
              'each_history_mean_positive': bool((masked.mean(axis=0) > 0).all()),
              'rate_guards': all(row['rate_safe'] for row in rows)}
    primary.update(checks=checks, supports_independent_confirmation=all(checks.values()),
                   positive_in_both_histories=repeat, history_mean_log10=masked.mean(axis=0).tolist(),
                   by_structure_log10={str(seed): v.tolist() for seed, v in zip(theta.SEEDS, masked)})
    secondary = {k: reduction(effects(lambda row: row[k])) for k in (
        'masked_alpha_dose_02_minus_dose_04', 'wide_masked_alpha_sham_minus_dose_04',
        'raw_alpha_carrier_matched_sham_minus_dose_04')}
    secondary['raw_bands_sham_minus_dose_04'] = {
        band: reduction(effects(lambda row: row['band_log10_sham_minus_active'][index]))
        for index, band in enumerate(s0.BANDS)}
    secondary['plateau_reference_distance_benefit'] = inference(effects(lambda row: row['benefit']).mean(axis=1))
    secondary['washout_reference_distance_benefit'] = inference(effects(lambda row: row['washout_benefit']).mean(axis=1))
    ppc = effects(lambda row: row['sst_clock_ppc']['active_minus_sham'])
    secondary['sst_clock_ppc'] = (inference(ppc.mean(axis=1)) if all(x is not None for x in ppc.flat)
                                  else {'complete_spike_timing_coverage': False})
    return {'primary': primary, 'secondary': secondary, 'n_structures': len(theta.SEEDS),
            'n_histories': len(rows), 'interpretation': 'Exploratory screen. Secondary inference is descriptive.'}


def analyze_suite(directory, *, write=True):
    root = Path(directory)
    manifest, gate, target = p.check_manifest(root)
    sources = {h: p.archive_summary(h) for h in theta.HISTORIES}
    errors, rows, accounting, report_hashes = [], [], [], {}
    ids = [job.get('job_id') for job in manifest['jobs']]
    if manifest['submission_status'] != 'submitted' or None in ids or len(set(ids)) != len(ids):
        errors.append('Incomplete or duplicate PBS submission')
    else:
        for job in manifest['jobs']:
            name = job['name']
            folder = root / name
            try:
                if (folder / 'worker_exit_code.txt').read_text().strip() != '0':
                    raise ValueError('Worker failed. Inspect job_live.log, pbs.err and failure JSON.')
                if (folder / 'git_commit.txt').read_text().strip() != manifest['commit']:
                    raise ValueError('Worker checkout differs from submission')
                pbs_log = folder / 'pbs.out'
                pbs = pbs_epilogue(pbs_log)
                if not pbs['final_accounting_available']:
                    raise ValueError('Final PBS accounting is pending')
                log = pbs_log.read_text()
                projects = re.findall(r'^\s*Project:\s+(\S+)\s*$', log, re.MULTILINE)
                job_ids = re.findall(r'^\s*Job Id:\s+(\S+)\s*$', log, re.MULTILINE)
                if (pbs['exit_status'] != 0 or not projects or projects[-1] != job['project'] or
                        not job_ids or job_ids[-1] != job['job_id']):
                    raise ValueError('Final PBS exit status, project or job ID differs from submission')
                accounting.append({'job': name, 'job_id': job['job_id'], 'project': job['project'], **pbs})
                rows.append(analyze_pair(folder, job, p.archive_pair(job, sources[job['history']]), gate, target))
                report_hashes[name] = sha256(folder / p.REPORT)
            except (OSError, ValueError, KeyError) as exc:
                errors.append(f'{name}: {exc}')
    result = {'status': 'incomplete_or_failed', 'errors': errors, 'completed_valid_runs': len(rows),
              'expected_runs': len(manifest['jobs']), 'protocol': p.PROTOCOL, 'commit': manifest['commit'],
              'code_sha256': manifest['code_sha256'], 'mechanism_sha256': manifest['mechanism_sha256'],
              'archive_summary_sha256': p.ARCHIVE_SHA256, 'run_report_sha256': report_hashes, 'pbs': accounting}
    if not errors:
        result.update(status='screen_complete', rows=rows, analysis=summarize(rows),
                      actual_ksu_by_project={project: sum(row['service_units'] for row in accounting
                                                        if row['project'] == project) / 1000. for project in p.PROJECTS})
        result['actual_ksu'] = sum(result['actual_ksu_by_project'].values())
        if write:
            frozen_json(root / p.SUMMARY, reference.signed(result))
    if write:
        save_json(root / p.STATUS, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', nargs='?', type=Path, default=p.suite_path())
    parser.add_argument('--verify-only', action='store_true', help='Reanalyze without replacing saved results')
    args = parser.parse_args()
    root = args.suite.resolve()
    result = analyze_suite(root, write=not args.verify_only)
    keys = ('status', 'completed_valid_runs', 'expected_runs', 'errors', 'actual_ksu', 'actual_ksu_by_project')
    overview = {key: result[key] for key in keys if key in result}
    if 'analysis' in result:
        overview['primary'] = result['analysis']['primary']
    print(json.dumps(overview, indent=2))
    print(f'SUITE_DIRECTORY={root}')
    return 0 if result['status'] == 'screen_complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
