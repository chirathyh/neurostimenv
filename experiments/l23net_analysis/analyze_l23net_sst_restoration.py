"""Audit the matched acute SST restoration pilot and report structure-level effects."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import h5py
import numpy as np

from experiments.l23net_analysis import alpha_field_on_protocol as alpha
from experiments.l23net_analysis import dose_response_protocol as dose
from experiments.l23net_analysis import reference60_protocol as reference
from experiments.l23net_analysis import s0_protocol as s0
from experiments.l23net_analysis import s1_analysis as s1
from experiments.l23net_analysis import sst_restoration_protocol as p
from experiments.l23net_analysis import analyze_l23net_theta_frequency as theta_analysis
from experiments.l23net_analysis.analyze_l23net_alpha_field_on import audit_worker_accounting
from experiments.l23net_analysis.analyze_l23net_dose_response import read_spikes
from experiments.l23net_analysis.r1_analysis import frozen_json, paired_inference
from experiments.l23net_analysis.r1_protocol import save_json, sha256
from experiments.l23net_analysis.replay_validation import canonical_json_sha256

ALPHA = list(s0.BANDS).index('alpha')


def verify_delivery(report):
    meta = report['window_protocol']
    build = report['build_audit']
    expected = build['expected_parameters']
    groups = build['restoration_targets']
    synapses = {f'synapse/{key}' for key in expected['connected_pairs']
                if key.startswith('HL23SST:') and expected['synaptic_gmax'][key] > 0}
    tonic = {'tonic/HL23PYR/apical'} | {
        f'tonic/{pop}/{section}' for pop in ('HL23SST', 'HL23PV', 'HL23VIP') for section in ('somatic', 'basal')}
    if set(groups) != synapses | tonic:
        raise ValueError('SST synaptic or tonic target groups are missing or unexpected')
    for key, group in groups.items():
        if key.startswith('synapse/'):
            pair = key.split('/')[1]
            initial = expected['synaptic_gmax'][pair]
            n = sum(r['checked_synaptic_groups'].get(pair, 0) for r in build['by_rank'])
            if group['count'] != n or not np.isclose(group['reference'] * .6, initial, rtol=1e-12, atol=1e-15):
                raise ValueError(f'Synaptic coverage or reference gmax differs for {key}')
        else:
            _, pop, section = key.split('/')
            initial = expected['tonic_g_s_per_cm2'][pop][section]
        if group['mdd'] != initial or not 0 <= initial < group['reference'] or group['count'] <= 0:
            raise ValueError(f'Invalid initial/reference conductance or coverage for {key}')
    count = sum(group['count'] for group in groups.values())
    schedule = p.schedule(*dose.TIMING_MS[3:])
    updates = meta['conductance_updates']
    updates_match = len(updates) == len(schedule) and all(
        row['time_ms'] == time and row['verified_parameters'] == count and
        np.isclose(row['fraction'], fraction, rtol=0, atol=1e-14)
        for row, (time, fraction) in zip(updates, schedule))
    if (not updates_match or meta['final_mdd_parameter_count'] != count or
            meta['restoration_protocol_sha256'] != canonical_json_sha256(p.PROTOCOL) or
            not meta['archived_replay_checked_before_restoration']):
        raise ValueError('Missing exact sham replay, complete conductance ramp or verified recovery')
    if (meta['max_field_v_per_m'] != 0 or meta['nonzero_field_samples'] != 0 or
            meta['tissue_coupling_observed'] or any(w['assigned_extracellular_peak_mV'] != 0 for w in report['windows'])):
        raise ValueError('The direct intervention must have zero applied field throughout')


def masked_alpha(folder, dt_ms):
    with h5py.File(folder / p.TRACE, 'r') as trace:
        if np.count_nonzero(trace['field_left_boundary_v_per_m'][:]):
            raise ValueError(f'Saved field is nonzero in {folder}')
        times, eeg = s0.CausalEEG(dt_ms).append(trace['eeg_v'][0])
    return {epoch: float(s0.log_powers(s0.epoch(times, eeg, *dose.EPOCHS_S[epoch]), alpha.EXCLUSION_HZ)[ALPHA])
            for epoch in ('plateau', 'late', 'washout')}


def analyze_pair(folder, job, source, gate, target, rate_ranges):
    archived_path, sham = source
    archived, _, _ = theta_analysis.audit_run(archived_path, gate)
    if archived != sham:
        raise ValueError('Sham report changed during the audit')
    theta_analysis.audit_assignment(sham, {**job, 'arm': 'sham'})
    restored = s1.audit_run(folder, gate)
    cfg = restored['configuration']['analysis']
    meta = restored['window_protocol']
    timing = tuple(cfg[key] for key in ('duration_ms', 'window_ms', 'excluded_ms',
                                        'stim_start_ms', 'stim_stop_ms', 'ramp_ms'))
    if (cfg['mode'] != 'restoration' or cfg['history'] != job['history'] or not cfg['restore_inhibition'] or
            timing != dose.TIMING_MS or restored['completed_simulated_ms'] != dose.TIMING_MS[0] or
            restored['build']['population_counts'] != dose.POPULATIONS or
            meta['decision'] != sham['window_protocol']['decision']):
        raise ValueError('Restoration run differs from the planned full-network history')
    verify_delivery(restored)
    alpha.verify_replay(sham, restored)
    s1.compare_prefix(archived_path, folder, sham, restored)
    read_spikes(folder, restored)

    dt = restored['replay_contract']['network']['dt_ms']
    sham_alpha, restored_alpha = (masked_alpha(path, dt) for path in (archived_path, folder))
    outcomes = [r['window_protocol']['outcomes'] for r in (sham, restored)]
    log_sham, log_restored = (np.array(r['stimulation']['log_powers']) for r in outcomes)
    scale = np.array(target['targets']['plateau']['scale_log10'])
    reference_direction = (log_sham - target['targets']['plateau']['mean_log10']) / scale
    size = np.linalg.norm(reference_direction)
    alignment = np.dot(reference_direction, (log_sham - log_restored) / scale) / size if size else 0.
    distance = {}
    for epoch, view in (('plateau', 'stimulation'), ('washout', 'washout')):
        distance[epoch] = [s0.scores(r[view]['log_powers'], target['targets'][epoch])['distance'] for r in outcomes]
    rates = {epoch: {name: s1.mean_rates(run, *(1000 * x for x in dose.EPOCHS_S[epoch]))
                     for name, run in (('sham', sham), ('restoration', restored))}
             for epoch in ('plateau', 'washout')}
    floor = p.SCREEN['rate_floor_fraction_of_reference_minimum']
    rate_safe = all(np.isfinite(value) and floor * rate_ranges[pop][0] <= value <= dose.RATE_LIMITS[pop]
                    for epoch in rates.values() for pop, value in epoch['restoration'].items())
    return {'seed': job['seed'], 'history': job['history'], 'history_seed': job['history_seed'],
            'masked_alpha_log10_power': {'sham': sham_alpha, 'restoration': restored_alpha},
            'masked_alpha_log10_benefit': {name: sham_alpha[name] - restored_alpha[name] for name in sham_alpha},
            'full_band_log10_benefit': dict(zip(s0.BANDS, (log_sham - log_restored).tolist())),
            'reference_distance': distance, 'shift_alignment': float(alignment),
            'plateau_reference_benefit': distance['plateau'][0] - distance['plateau'][1],
            'washout_reference_benefit': distance['washout'][0] - distance['washout'][1],
            'rates_hz': rates, 'rate_safe': rate_safe}


def summarize(rows):
    matched = {(row['seed'], row['history']): row for row in rows}
    if len(matched) != len(rows) or set(matched) != {(s, h) for s in p.SEEDS for h in p.HISTORIES}:
        raise ValueError('Inference requires both histories of every planned structure')

    def pairs(measure):
        return np.asarray([[measure(matched[s, h]) for h in p.HISTORIES] for s in p.SEEDS])

    def infer(measure):
        return paired_inference(pairs(measure).mean(axis=1))

    alpha_pairs = pairs(lambda row: row['masked_alpha_log10_benefit']['plateau'])
    primary = theta_analysis.percent_reduction(paired_inference(alpha_pairs.mean(axis=1)))
    repeat = int((alpha_pairs > 0).all(axis=1).sum())
    checks = {'practical_alpha_reduction': primary['geometric_percent_reduction'] >= p.SCREEN['minimum_alpha_reduction_percent'],
              'structure_repeatability': repeat >= p.SCREEN['minimum_structures_positive_in_both_histories'],
              'both_history_means_positive': bool((alpha_pairs.mean(axis=0) > 0).all()),
              'rate_guards': all(row['rate_safe'] for row in rows)}
    primary.update(positive_in_both_histories=repeat, checks=checks,
                   history_mean_log10=alpha_pairs.mean(axis=0).tolist(),
                   by_structure_log10={str(seed): values.tolist() for seed, values in zip(p.SEEDS, alpha_pairs)},
                   supports_acute_alpha_reachability=all(checks.values()))
    secondary = {name: infer(lambda row: row[name]) for name in (
        'plateau_reference_benefit', 'shift_alignment', 'washout_reference_benefit')}
    secondary['full_band_power_reduction'] = {
        band: theta_analysis.percent_reduction(infer(lambda row: row['full_band_log10_benefit'][band]))
        for band in s0.BANDS}
    secondary['masked_alpha_reduction_by_epoch'] = {
        epoch: theta_analysis.percent_reduction(infer(lambda row: row['masked_alpha_log10_benefit'][epoch]))
        for epoch in ('late', 'washout')}
    reference_checks = {'closer_to_reference': secondary['plateau_reference_benefit']['mean'] > 0,
                        'aligned_with_reference': secondary['shift_alignment']['mean'] > 0,
                        'full_alpha_reduction': secondary['full_band_power_reduction']['alpha']['mean'] > 0}
    return {'primary': primary, 'secondary': secondary, 'reference_checks': reference_checks,
            'supports_mechanism_followup': all(checks.values()) and all(reference_checks.values()),
            'interpretation': 'Four-structure exploratory positive control. Intervals are nominal.'}


def audit_job(suite, job, manifest, gate, target, rate_ranges, archives):
    folder = suite / job['name']
    accounting = audit_worker_accounting(folder, job, manifest['commit'])
    pair = p.archived_sham(job, archives[job['history']])
    row = analyze_pair(folder, job, pair, gate, target, rate_ranges)
    return row, {**accounting, 'run_report_sha256': sha256(folder / p.REPORT)}


def analyze_suite(suite, *, write=True):
    suite = Path(suite).resolve()
    manifest, gate, target = p.check_manifest(suite)
    archives = {h: alpha.archive_summary(h) for h in p.HISTORIES}
    rates = p.reference_rates(suite)
    problems, rows, pbs = [], [], []
    ids = [job.get('job_id') for job in manifest['jobs']]
    if manifest['submission_status'] != 'submitted' or None in ids or len(ids) != len(set(ids)):
        problems.append('Incomplete or duplicate submission. Wait for the full cohort.')
    else:
        for job in manifest['jobs']:
            try:
                row, accounting = audit_job(suite, job, manifest, gate, target, rates, archives)
                rows.append(row)
                pbs.append(accounting)
            except (OSError, ValueError, KeyError) as exc:
                problems.append(f"{job['name']}: {exc}")
    result = {'status': 'incomplete_or_failed', 'errors': problems, 'completed_valid_runs': len(rows),
              'expected_runs': len(ids), 'protocol': p.PROTOCOL, 'commit': manifest['commit'],
              'code_sha256': manifest['code_sha256'], 'mechanism_sha256': manifest['mechanism_sha256'],
              'manifest_sha256': sha256(suite / 'submission.json'), 'reference_rate_ranges_hz': rates,
              'rows': rows, 'pbs': pbs}
    if not problems:
        costs = {project: sum(row['service_units'] for row in pbs if row['project'] == project) / 1000.
                 for project in p.PROJECTS}
        result.update(status='pilot_complete', analysis=summarize(rows), actual_ksu_by_project=costs,
                      actual_ksu=sum(costs.values()))
        if write:
            frozen_json(suite / p.SUMMARY, reference.signed(result))
    if write:
        save_json(suite / p.STATUS, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', nargs='?', type=Path, default=p.suite_path())
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    result = analyze_suite(args.suite, write=not args.verify_only)
    keys = ('status', 'completed_valid_runs', 'expected_runs', 'errors', 'actual_ksu', 'actual_ksu_by_project')
    overview = {key: result[key] for key in keys if key in result}
    if 'analysis' in result:
        overview['primary'] = result['analysis']['primary']
        overview['supports_mechanism_followup'] = result['analysis']['supports_mechanism_followup']
    print(json.dumps(overview, indent=2))
    print(f'SUITE_DIRECTORY={args.suite.resolve()}')
    return 0 if result['status'] == 'pilot_complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
