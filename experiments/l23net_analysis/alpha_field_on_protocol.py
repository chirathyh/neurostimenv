"""Frozen single-block 0.4 V/m alpha screen with reused counterfactuals."""

import json
from pathlib import Path

from experiments.l23net_analysis import dose_response_protocol as dose
from experiments.l23net_analysis import reference60_protocol as reference
from experiments.l23net_analysis import theta_frequency_protocol as archived
from experiments.l23net_analysis.r1_protocol import sha256

ROOT = dose.ROOT
SUMMARY = 'alpha_field_on_summary.json'
STATUS = 'alpha_field_on_status.json'
REPORT = 'l23net_s1_run.json'
TRACE = 'l23net_s1_trace.h5'
SPIKES = 'l23net_s1_spikes.h5'
ARM = 'fixed_alpha'
FREQUENCY_HZ = 10.
AMPLITUDE = .4
EXCLUSION_HZ = (9.5, 10.5)
WIDE_EXCLUSION_HZ = (9., 11.)
PROJECTS = ('fa32', 'ny83')
ARCHIVE_SHA256 = {
    '1': '99cf63362b3bb5eec8a0bafa1765bf716a15b4fb617bd0cb86bdee775be14e7f',
    '2': '3f9274b9a322f19157e6e0d07db6e75742f5c8c4dafa6a228f98c7408300c859',
}
SCREEN = {'minimum_reduction_percent': 10., 'minimum_positive_structures': 6,
          'minimum_positive_in_both_histories': 4}
PROTOCOL = {
    'version': 1, 'name': 'l23net_alpha_field_on', 'project_priority': list(PROJECTS),
    'seeds': list(archived.SEEDS), 'histories': list(archived.HISTORIES),
    'archive_summary_sha256': ARCHIVE_SHA256, 'resources': dose.RESOURCES,
    'timing_ms': list(dose.TIMING_MS), 'epochs_s': dose.EPOCHS_S,
    'frequency_hz': FREQUENCY_HZ, 'amplitude_v_per_m': AMPLITUDE,
    'direction': dose.DIRECTION, 'phase_at_onset_rad': 0., 'dc_v_per_m': 0.,
    'alpha_exclusion_hz': list(EXCLUSION_HZ), 'wide_alpha_exclusion_hz': list(WIDE_EXCLUSION_HZ),
    'reference60_target_sha256': dose.PROTOCOL['reference60_target_sha256'],
    'primary': '29–49 s log10(sham / 0.4 V/m) power across 8–9.5 and 10.5–12 Hz.',
    'inference': 'Average both matched OU histories in each structure before inference.',
    'secondary': 'Matched 0.2 V/m contrast, raw band powers, Healthy reference distance, washout, '
                 'wider carrier exclusion, sham plus matched 10 Hz carrier, and SST clock locking.',
    'screen': SCREEN,
}


def suite_path(retry=None):
    name = 'l23net_alpha_field_on_v1' if retry is None else f'l23net_alpha_field_on_v1_retry{retry}'
    return ROOT / 'results' / name


def jobs():
    return [dict(name=f'h{history}_s{job["seed"]}_dose_04', history=history,
                 seed=job['seed'], history_seed=job['history_seed'], arm=ARM)
            for history in archived.HISTORIES for job in archived.jobs(history) if job['arm'] == ARM]


def code_hashes():
    directory = Path('experiments/l23net_analysis')
    files = [directory / name for name in ('alpha_field_on_protocol.py', 'run_l23net_alpha_field_on.py',
                                          'analyze_l23net_alpha_field_on.py',
                                          'nci/submit_l23net_alpha_field_on.py',
                                          'nci/run_l23net_alpha_field_on_worker.sh', 'nci/g1b_preflight.py')]
    files.append(Path('configs/analysis/l23net_alpha_field_on.yaml'))
    return {**archived.code_hashes(), **{str(file): sha256(ROOT / file) for file in files}}


def archive_summary(history):
    directory = archived.suite_path(history)
    summary = reference.load_signed(directory / archived.SUMMARY)
    if (summary['sha256'] != ARCHIVE_SHA256[str(history)] or
            summary['code_sha256'] != archived.code_hashes() or
            summary['mechanism_sha256'] != dose.mechanism_hashes()):
        raise ValueError(f'Theta frequency archive {directory} differs from the frozen source')
    return summary


def archive_pair(job, summary):
    """Check the signed report identities and locate each of the two recordings."""
    root = archived.suite_path(job['history'])
    pair = {}
    for arm in ('sham', ARM):
        folder = root / f's{job["seed"]}_{arm}'
        if sha256(folder / REPORT) != summary['run_report_sha256'][folder.name]:
            raise ValueError(f'Archived report differs from the signed record in {folder}')
        for filename in (TRACE, SPIKES):
            if not (folder / filename).is_file() or not (folder / filename).stat().st_size:
                raise FileNotFoundError(folder / filename)
        report = json.loads((folder / REPORT).read_text())
        decision = report['window_protocol']['decision']
        background = report['build_audit']['background_history']
        assignment = (decision['delivered_arm'], decision['amplitude_v_per_m'], decision['frequency_hz'])
        expected = ('sham', 0., 0.) if arm == 'sham' else (ARM, archived.AMPLITUDE, FREQUENCY_HZ)
        if (report['status'] != 'passed' or assignment != expected or
                (decision['field_direction'], decision['phase_rad_at_onset'], decision['decision_time_ms']) !=
                (dose.DIRECTION, 0., dose.TIMING_MS[3]) or
                not decision['screen']['eligible'] or not decision['baseline_rates_safe'] or
                background['history_seed'] != job['history_seed']):
            raise ValueError(f'Archived trajectory differs from the expected matched action in {folder}')
        pair[arm] = folder, report
    verify_replay(pair['sham'][1], pair[ARM][1])
    return pair


def verify_replay(sham, counterfactual):
    """Identical model, input history and hashed native prefix through field onset."""
    for key in ('replay_contract', 'seed_manifest', 'structure'):
        if sham[key] != counterfactual[key]:
            raise ValueError(f'Archived replay disagrees in {key}')
    for key in ('invariant_sha256', 'background_history'):
        if sham['build_audit'][key] != counterfactual['build_audit'][key]:
            raise ValueError(f'Archived replay disagrees in {key}')
    if (sham['window_protocol']['prestimulation_eeg_dipole_sha256'] !=
            counterfactual['window_protocol']['prestimulation_eeg_dipole_sha256']):
        raise ValueError('Archived replay has different prestimulation EEG or dipole')
    count = round(dose.TIMING_MS[3] / dose.TIMING_MS[1])
    first, second = (report['windows'][:count] for report in (sham, counterfactual))
    if len(first) != count or len(second) != count or any(a['spikes'] != b['spikes'] for a, b in zip(first, second)):
        raise ValueError('Archived replay has different or missing prestimulation spikes')


def check_manifest(directory):
    root = Path(directory)
    manifest = json.loads((root / 'submission.json').read_text())
    gate, target, _ = dose.load_reference(root)
    planned = jobs()
    actual = [{key: job[key] for key in spec} for spec, job in zip(planned, manifest['jobs'])]
    if (len(manifest['jobs']) != len(planned) or actual != planned or
            any(job.get('project') not in PROJECTS and
                (job.get('project') is not None or job.get('job_id') or job.get('submission_attempted'))
                for job in manifest['jobs']) or
            manifest['protocol'] != PROTOCOL or manifest['s0_sha256'] != gate['sha256'] or
            manifest['code_sha256'] != code_hashes() or manifest['mechanism_sha256'] != dose.mechanism_hashes() or
            ARM not in gate['allowed_arms']):
        raise ValueError('Submission differs from the frozen alpha field-on protocol')
    return manifest, gate, target
