"""Plan or submit the single-block alpha screen on Gadi. Dry run by default."""

import argparse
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
from experiments.l23net_analysis.r1_protocol import save_json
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


def worker_command(suite, manifest, index):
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
    if predecessor >= 0:
        command.extend(['-W', f"depend=afterok:{manifest['jobs'][predecessor]['job_id']}"])
    return [*command, str(WORKER)]


def submit_jobs(suite, manifest):
    path = suite / 'submission.json'
    save_json(path, manifest)
    print(f'SUITE_DIRECTORY={suite}', flush=True)
    ids = set()
    try:
        for index, job in enumerate(manifest['jobs']):
            (suite / job['name']).mkdir()
            job['submission_attempted'] = True
            save_json(path, manifest)
            response = subprocess.check_output(worker_command(suite, manifest, index), cwd=ROOT, text=True).strip()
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
    manifest['submission_status'] = 'submitted'
    save_json(path, manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--available-ksu', nargs=2, type=float, metavar=('FA32', 'NY83'),
                        help='Dry-run balances in project priority order')
    parser.add_argument('--max-concurrent', type=int, default=8)
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args(argv)
    if not 1 <= args.max_concurrent <= 8:
        parser.error('Set --max-concurrent to a value from 1 through 8')
    if args.submit and args.available_ksu is not None:
        parser.error('Submission requires live nci_account balances')

    jobs = p.jobs()
    suite = p.suite_path()
    source = theta.suite_path(1)
    if any(char in str(suite) for char in ',\n\r'):
        raise ValueError('Suite path contains a delimiter unsupported by qsub')
    gate, _, _ = dose.load_reference(source)
    if p.ARM not in gate['allowed_arms']:
        raise ValueError('The axial alpha action is missing from the frozen qualification')
    old = {h: p.archive_summary(h) for h in theta.HISTORIES}
    for job in jobs:
        p.archive_pair(job, old[job['history']])
    balances, snapshots = (live_balances(len(jobs)) if args.available_ksu is None else
                          (dict(zip(p.PROJECTS, args.available_ksu)), {}))
    plan = allocate_projects(jobs, balances)
    reservations = {project: round(sum(j['project'] == project for j in plan) * dose.RESERVATION_KSU, 3)
                    for project in p.PROJECTS}
    overview = {'new_trajectories': len(plan), 'reused_shams': len(plan), 'reused_dose_02': len(plan),
                'resources_per_worker': dose.RESOURCES, 'max_concurrent': args.max_concurrent,
                'projects': {project: {'jobs': sum(j['project'] == project for j in plan),
                                       'available_ksu': balances.get(project), 'max_reserved_ksu': reservations[project]}
                             for project in p.PROJECTS},
                'estimated_ksu_at_historical_runtime': round(len(plan) * 1.622, 2),
                'suite': str(suite), 'suite_exists': suite.exists()}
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
                'mechanism_sha256': dose.mechanism_hashes(), 's0_sha256': gate['sha256'], 'jobs': plan,
                'max_concurrent': args.max_concurrent, 'available_ksu': balances, 'reserved_ksu': reservations,
                'account_snapshot': snapshots, 'submission_status': 'submitting'}
    try:
        suite.mkdir()
    except FileExistsError as exc:
        raise ValueError(f'{suite} already exists. Inspect its submission manifest and job IDs.') from exc
    for name in PREREQUISITES:
        shutil.copy2(source / name, suite / name)
    submit_jobs(suite, manifest)
    print('After all workers exit: python3 -u experiments/l23net_analysis/analyze_l23net_alpha_field_on.py')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
