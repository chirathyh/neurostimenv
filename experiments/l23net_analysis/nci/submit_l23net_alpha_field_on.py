"""Plan or submit the single-block alpha screen on Gadi. Dry run by default."""

import argparse
import fcntl
import importlib.metadata
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.l23net_analysis import alpha_field_on_protocol as p
from experiments.l23net_analysis import dose_response_protocol as dose
from experiments.l23net_analysis import theta_frequency_protocol as theta
from experiments.l23net_analysis.nci.submit_l23net_r1 import parse_balance
from experiments.l23net_analysis.r1_protocol import save_json, sha256
from experiments.l23net_analysis.s2_pilot_protocol import PREREQUISITES

WORKER = Path(__file__).with_name('run_l23net_alpha_field_on_worker.sh')


def capacity(available_ksu):
    if not math.isfinite(available_ksu) or available_ksu < 0:
        raise ValueError('Project availability must be a finite nonnegative value')
    return math.floor((available_ksu + 1e-10) / dose.RESERVATION_KSU)


def allocate_projects(jobs, balances):
    remaining = list(jobs)
    plan = []
    for project in p.PROJECTS:
        count = min(len(remaining), capacity(balances.get(project, 0.)))
        plan.extend({**job, 'project': project} for job in remaining[:count])
        remaining = remaining[count:]
    if remaining:
        raise ValueError(f'Only {len(plan)} of {len(jobs)} requested-walltime reservations fit. No jobs submitted.')
    return plan


def live_balances(count):
    balances, snapshots = {}, {}
    for project in p.PROJECTS:
        snapshots[project] = subprocess.check_output(['nci_account', '-P', project], text=True)
        balances[project] = parse_balance(snapshots[project])
        if sum(capacity(balance) for balance in balances.values()) >= count:
            break
    return balances, snapshots


def worker_command(suite, manifest, index, first=0):
    job = manifest['jobs'][index]
    folder = suite / job['name']
    variables = {'SUITE_DIRECTORY': suite, 'ALPHA_JOB_NAME': job['name'], 'ALPHA_HISTORY': job['history'],
                 'STRUCTURE_SEED': job['seed'], 'HISTORY_SEED': job['history_seed'],
                 'EXPECTED_COMMIT': manifest['commit']}
    options = ','.join(f'{key}={value}' for key, value in variables.items())
    r = dose.RESOURCES
    resources = f"ncpus={r['ncpus']},mem={r['memory_gb']}GB,walltime={r['walltime']},jobfs=10GB,storage=gdata/ny83"
    command = ['qsub', '-P', job['project'], '-q', r['queue'], '-l', resources, '-N', f'l23af{index:02d}',
               '-v', options, '-o', str(folder / 'pbs.out'), '-e', str(folder / 'pbs.err')]
    predecessor = index - manifest['max_concurrent']
    if predecessor >= first:
        command.extend(['-W', f"depend=afterok:{manifest['jobs'][predecessor]['job_id']}"])
    return [*command, str(WORKER)]


def submit_jobs(suite, manifest, first=0, stop=None):
    path = suite / 'submission.json'
    jobs = manifest['jobs']
    if stop is None:
        stop = len(jobs)
    manifest['submission_status'] = 'submitting'
    save_json(path, manifest)
    print(f'SUITE_DIRECTORY={suite}', flush=True)
    ids = {job['job_id'] for job in jobs if 'job_id' in job}
    try:
        for index in range(first, stop):
            job = jobs[index]
            if job.get('submission_attempted'):
                raise ValueError(f"Submission has already been attempted for {job['name']}")
            (suite / job['name']).mkdir()
            job['submission_attempted'] = True
            save_json(path, manifest)
            response = subprocess.check_output(worker_command(suite, manifest, index, first), cwd=ROOT, text=True).strip()
            if not re.fullmatch(r'\d+(?:\.[\w.-]+)?', response) or response in ids:
                job['unexpected_qsub_response'] = response
                raise ValueError('Unexpected or duplicate qsub response')
            job['job_id'] = response
            ids.add(response)
            save_json(path, manifest)
            print(f"{job['name']} -> {job['project']} {response}", flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(submission_status='partial_failure', submission_error=repr(exc))
        save_json(path, manifest)
        print(f'Check {path} and qstat for already submitted jobs before recovering.', file=sys.stderr)
        raise
    manifest['submission_status'] = 'submitted' if stop == len(jobs) else 'canary_submitted'
    save_json(path, manifest)


def verify_canary(suite, sources):
    from experiments.l23net_analysis.analyze_l23net_alpha_field_on import analyze_pair, audit_worker_accounting

    manifest, gate, target = p.check_manifest(suite)
    first, *rest = manifest['jobs']
    if (manifest['submission_status'] != 'canary_submitted' or not first.get('job_id') or
            any(j.get('submission_attempted') or j.get('job_id') for j in rest)):
        raise ValueError('Remaining jobs require one canary submission and no previous attempts at the other jobs')
    folder = suite / first['name']
    try:
        accounting = audit_worker_accounting(folder, first, manifest['commit'])
        analyze_pair(folder, first, p.archive_pair(first, sources[first['history']]), gate, target)
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(f'Canary is not technically complete. Inspect {folder}. {exc}') from exc
    return manifest, {**accounting, 'run_report_sha256': sha256(folder / p.REPORT)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--available-ksu', nargs=2, type=float, metavar=('FA32', 'NY83'),
                        help='Dry-run balances in project priority order')
    parser.add_argument('--max-concurrent', type=int, default=8)
    parser.add_argument('--stage', choices=('all', 'canary', 'remaining'), default='all',
                        help='Submit the complete cohort, one full worker, or the remainder after the canary pass')
    parser.add_argument('--retry', type=int, help='Use a new numbered retry suite and preserve the earlier attempt')
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args(argv)
    if not 1 <= args.max_concurrent <= 8:
        parser.error('Set --max-concurrent to a value from 1 through 8')
    if args.submit and args.available_ksu is not None:
        parser.error('Submission requires live nci_account balances')
    if args.retry is not None and (args.retry < 1 or args.stage == 'all'):
        parser.error('Use a positive --retry number with --stage canary or --stage remaining')

    jobs = p.jobs()
    suite = p.suite_path(args.retry)
    source = theta.suite_path(1)
    if any(char in str(suite) for char in ',\n\r'):
        raise ValueError('Suite path contains a delimiter unsupported by qsub')
    gate, _, _ = dose.load_reference(source)
    if p.ARM not in gate['allowed_arms']:
        raise ValueError('The axial alpha action is missing from the frozen qualification')
    old = {h: p.archive_summary(h) for h in theta.HISTORIES}
    for job in jobs:
        p.archive_pair(job, old[job['history']])
    existing, canary = None, None
    if args.stage == 'remaining':
        existing, canary = verify_canary(suite, old)
        jobs = existing['jobs'].copy()
    first = 1 if args.stage == 'remaining' else 0
    stop = 1 if args.stage == 'canary' else len(jobs)
    count = stop - first
    balances, snapshots = (live_balances(count) if args.available_ksu is None else
                          (dict(zip(p.PROJECTS, args.available_ksu)), {}))
    plan = allocate_projects(jobs[first:stop], balances)
    jobs[first:stop] = plan
    reservations = {project: round(sum(j['project'] == project for j in plan) * dose.RESERVATION_KSU, 3)
                    for project in p.PROJECTS}
    overview = {'stage': args.stage, 'new_trajectories': count, 'total_planned_trajectories': len(jobs),
                'reused_shams': count, 'reused_dose_02': count,
                'resources_per_worker': dose.RESOURCES, 'max_concurrent': args.max_concurrent,
                'projects': {project: {'jobs': sum(j['project'] == project for j in plan),
                                       'available_ksu': balances.get(project), 'max_reserved_ksu': reservations[project]}
                             for project in p.PROJECTS},
                'estimated_ksu_at_historical_runtime': round(count * 1.622, 2),
                'suite': str(suite), 'suite_exists': suite.exists()}
    if canary is not None:
        overview['validated_canary'] = canary
    print(json.dumps(overview, indent=2), flush=True)
    if not args.submit:
        print('Dry run. Add --submit to submit the 0.4 V/m workers.')
        return 0

    if not shutil.which('qsub'):
        raise ValueError('Run submission on a Gadi login node')
    expected = gate['reference_contract']['package_versions']
    installed = {name: importlib.metadata.version(name) for name in expected}
    if installed != expected:
        raise ValueError(f'Environment differs from the archived workers: expected {expected}, installed {installed}')
    subprocess.run([sys.executable, '-m', 'pip', 'check'], cwd=ROOT, check=True)
    for options in (['--quiet'], ['--cached', '--quiet']):
        subprocess.run(['git', 'diff', *options], cwd=ROOT, check=True)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    manifest = {'protocol': p.PROTOCOL, 'commit': commit, 'code_sha256': p.code_hashes(),
                'mechanism_sha256': dose.mechanism_hashes(), 's0_sha256': gate['sha256'], 'jobs': jobs,
                'max_concurrent': args.max_concurrent, 'available_ksu': balances, 'reserved_ksu': reservations,
                'account_snapshot': snapshots, 'submission_status': 'submitting'}
    if existing is None:
        try:
            suite.mkdir()
        except FileExistsError as exc:
            raise ValueError(f'{suite} already exists. Inspect its submission manifest and job IDs.') from exc
        for name in PREREQUISITES:
            shutil.copy2(source / name, suite / name)
        submit_jobs(suite, manifest, first, stop)
    else:
        if commit != existing['commit']:
            raise ValueError('Use the canary checkout for the remainder of this suite')
        with (suite / '.submission.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if json.loads((suite / 'submission.json').read_text()) != existing:
                raise ValueError('The submission changed while validating the canary. Inspect the recorded job IDs.')
            manifest['validated_canary'] = canary
            submit_jobs(suite, manifest, first, stop)
    if args.stage == 'canary':
        retry = '' if args.retry is None else f' --retry {args.retry}'
        print(f'After the canary exits: python3 -u {Path(__file__).resolve().relative_to(ROOT)}{retry} --stage remaining')
    else:
        print(f'After all workers exit: python3 -u experiments/l23net_analysis/analyze_l23net_alpha_field_on.py "{suite}"')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
