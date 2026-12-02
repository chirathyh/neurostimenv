"""Frozen matched acute SST-inhibition restoration pilot in L23Net."""

import json
import math
from pathlib import Path

from experiments.l23net_analysis import alpha_field_on_protocol as alpha
from experiments.l23net_analysis import dose_response_protocol as dose
from experiments.l23net_analysis import reference60_protocol as reference
from experiments.l23net_analysis import theta_frequency_protocol as theta
from experiments.l23net_analysis.r1_protocol import sha256

ROOT = dose.ROOT
PROJECTS = alpha.PROJECTS
SEEDS = theta.SEEDS[::2]
HISTORIES = theta.HISTORIES
REPORT, TRACE, SPIKES = alpha.REPORT, alpha.TRACE, alpha.SPIKES
SUMMARY = 'sst_restoration_summary.json'
STATUS = 'sst_restoration_status.json'
RAMP_UPDATES = 20
SCREEN = {'minimum_alpha_reduction_percent': 10., 'minimum_structures_positive_in_both_histories': 3,
          'rate_floor_fraction_of_reference_minimum': .5}
PROTOCOL = {
    'name': 'l23net_sst_restoration', 'version': 1,
    'project_priority': list(PROJECTS), 'resources': dose.RESOURCES,
    'seeds': list(SEEDS), 'histories': list(HISTORIES),
    'selection': 'Every second structure in ascending archived seed order.',
    'archive_summary_sha256': alpha.ARCHIVE_SHA256,
    'reference60_target_sha256': dose.PROTOCOL['reference60_target_sha256'],
    'timing_ms': list(dose.TIMING_MS), 'epochs_s': dose.EPOCHS_S,
    'field_v_per_m': 0., 'mdd_at_initialization': True,
    'intervention': 'Live SST-origin recurrent gmax and affected tonic conductances restored to the reference table.',
    'ramp': {'profile': 'raised cosine, sample and hold', 'updates_per_edge': RAMP_UPDATES},
    'primary': '29–49 s log10(sham / restoration) alpha power across 8–9.5 and 10.5–12 Hz.',
    'alpha_exclusion_hz': list(alpha.EXCLUSION_HZ),
    'secondary': 'Full theta/alpha/low-beta, reference proximity and alignment, late, washout, and population rates.',
    'inference': 'Average both matched OU histories within each structure. Pilot, with no significance gate.',
    'screen': SCREEN,
}


def suite_path(retry=None):
    suffix = '' if retry is None else f'_retry{retry}'
    return ROOT / 'results' / f'l23net_sst_restoration_v1{suffix}'


def jobs():
    return [dict(name=f'h{history}_s{seed}_restoration', seed=seed, history=history,
                 history_seed=3470000 + 10 * seed + history)
            for history in HISTORIES for seed in SEEDS]


def schedule(start_ms, stop_ms, ramp_ms):
    """Hold each coefficient until the next scheduled integration left boundary."""
    increments = [(i / RAMP_UPDATES, .5 * (1 - math.cos(math.pi * i / RAMP_UPDATES)))
                  for i in range(1, RAMP_UPDATES + 1)]
    return ([(start_ms + ramp_ms * u, value) for u, value in increments] +
            [(stop_ms - ramp_ms * (1 - u), 1 - value) for u, value in increments])


def code_hashes():
    base = Path('experiments/l23net_analysis')
    paths = [base / name for name in (
        'sst_restoration_protocol.py', 'run_l23net_sst_restoration.py', 'analyze_l23net_sst_restoration.py',
        'nci/submit_l23net_sst_restoration.py', 'nci/run_l23net_sst_restoration_worker.sh')]
    paths.append(Path('configs/analysis/l23net_sst_restoration.yaml'))
    paths.extend(Path('setup/circuits/L23Net') / name for name in ('utils.py', 'Circuit_param.xls', 'net_functions.hoc'))
    return {**alpha.code_hashes(), **{str(path): sha256(ROOT / path) for path in paths}}


def archived_sham(job, summary):
    folder = theta.suite_path(job['history']) / f"s{job['seed']}_sham"
    path = folder / REPORT
    if sha256(path) != summary['run_report_sha256'][folder.name]:
        raise ValueError(f'Sham report differs from the frozen archive in {folder}')
    for name in (TRACE, SPIKES):
        if (folder / name).stat().st_size == 0:
            raise ValueError(f'Empty archived sham {folder / name}')
    report = json.loads(path.read_text())
    meta = report['window_protocol']
    decision = meta['decision']
    if (report['status'] != 'passed' or report['errors'] or report['completed_simulated_ms'] != dose.TIMING_MS[0] or
            report['seed_manifest']['experiment_seed'] != job['seed'] or
            report['build_audit']['background_history']['history_seed'] != job['history_seed'] or
            decision['requested_arm'] != 'sham' or decision['delivered_arm'] != 'sham' or
            decision['amplitude_v_per_m'] != 0. or decision['frequency_hz'] != 0. or
            decision['decision_time_ms'] != dose.TIMING_MS[3] or not decision['screen']['eligible'] or
            not decision['baseline_rates_safe'] or meta['nonzero_field_samples'] != 0):
        raise ValueError(f'Unexpected matched sham assignment in {folder}')
    return folder, report


def check_manifest(directory):
    root = Path(directory)
    manifest = json.loads((root / 'submission.json').read_text())
    gate, target, _ = dose.load_reference(root)
    planned = jobs()
    actual = [{key: row[key] for key in spec} for row, spec in zip(manifest['jobs'], planned)]
    if (len(manifest['jobs']) != len(planned) or actual != planned or
            manifest['protocol'] != PROTOCOL or manifest['s0_sha256'] != gate['sha256'] or
            manifest['code_sha256'] != code_hashes() or manifest['mechanism_sha256'] != dose.mechanism_hashes() or
            any(row.get('submission_attempted') and row.get('project') not in PROJECTS for row in manifest['jobs'])):
        raise ValueError('Submission differs from the frozen SST restoration pilot')
    return manifest, gate, target


def reference_rates(directory):
    """Read the signed calibration already validated by dose.load_reference."""
    source = reference.load_signed(Path(directory) / 'reference60_summary.json')
    ranges = {}
    for pop in dose.POPULATIONS:
        values = [row['rates_hz']['plateau'][pop] for row in source['rows']]
        if len(values) != len(reference.SEEDS) or any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError(f'Invalid reference rates for {pop}')
        ranges[pop] = [min(values), max(values)]
    return ranges
