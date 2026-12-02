"""Plan the Gadi SST-restoration pilot and release seven jobs after a technical canary."""

import argparse
import fcntl
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.l23net_analysis import alpha_field_on_protocol as alpha
from experiments.l23net_analysis import dose_response_protocol as dose
from experiments.l23net_analysis import sst_restoration_protocol as p
from experiments.l23net_analysis import theta_frequency_protocol as theta
from experiments.l23net_analysis.nci.submit_l23net_alpha_field_on import allocate_projects, live_balances
from experiments.l23net_analysis.r1_protocol import save_json
from experiments.l23net_analysis.s2_pilot_protocol import PREREQUISITES

WORKER = Path(__file__).with_name('run_l23net_sst_restoration_worker.sh')
HISTORICAL_KSU_PER_RUN = 26.93012 / 16


def worker_command(suite, job, commit):
    folder = suite / job['name']
    variables = {'SUITE_DIRECTORY': suite, 'RESTORATION_JOB_NAME': job['name'], 'RESTORATION_HISTORY': job['history'],
                 'STRUCTURE_SEED': job['seed'], 'HISTORY_SEED': job['history_seed'], 'EXPECTED_COMMIT': commit}
    exported = ','.join(f'{key}={value}' for key, value in variables.items())
    r = dose.RESOURCES
    resources = f"ncpus={r['ncpus']},mem={r['memory_gb']}GB,walltime={r['walltime']},jobfs=10GB,storage=gdata/ny83"
    return ['qsub', '-P', job['project'], '-q', r['queue'], '-l', resources,
            '-N', f"l23r{job['history']}{job['seed']}", '-v', exported,
            '-o', str(folder / 'pbs.out'), '-e', str(folder / 'pbs.err'), str(WORKER)]


def dispatch(suite, manifest, first, stop):
    path = suite / 'submission.json'
    jobs = manifest['jobs']
    ids = {job['job_id'] for job in jobs if job.get('job_id')}
    manifest['submission_status'] = 'submitting'
    save_json(path, manifest)
    print(f'SUITE_DIRECTORY={suite}', flush=True)
    try:
        for job in jobs[first:stop]:
            if job.get('submission_attempted') or job.get('job_id'):
                raise ValueError(f"PBS submission already attempted for {job['name']}")
            (suite / job['name']).mkdir()
            job['submission_attempted'] = True
            save_json(path, manifest)
            response = subprocess.check_output(worker_command(suite, job, manifest['commit']), cwd=ROOT, text=True).strip()
            if not re.fullmatch(r'\d+\.gadi-pbs', response) or response in ids:
                raise ValueError(f'Unexpected or duplicate qsub response {response!r}. Check qstat before retrying.')
            job['job_id'] = response
            ids.add(response)
            save_json(path, manifest)
            print(f"{job['name']} -> {job['project']} {response}", flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(submission_status='partial_failure', submission_error=repr(exc))
        save_json(path, manifest)
        print(f'Inspect {path} and qstat before attempting recovery.', file=sys.stderr)
        raise
    manifest['submission_status'] = 'submitted' if stop == len(jobs) else 'canary_submitted'
    save_json(path, manifest)


def validate_canary(suite, archives):
    from experiments.l23net_analysis.analyze_l23net_sst_restoration import audit_job

    manifest, gate, target = p.check_manifest(suite)
    canary, *rest = manifest['jobs']
    if (manifest['submission_status'] != 'canary_submitted' or not canary.get('job_id') or
            any(job.get('job_id') or job.get('submission_attempted') for job in rest)):
        raise ValueError('Release requires exactly one submitted canary and no earlier attempts at the remainder')
    try:
        _, accounting = audit_job(suite, canary, manifest, gate, target, p.reference_rates(suite), archives)
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(f"Canary is awaiting a technical pass. Inspect {suite / canary['name']}. {exc}") from exc
    return manifest, accounting


def check_login(gate):
    if not shutil.which('qsub'):
        raise ValueError('Run --submit on a Gadi login node')
    expected = gate['reference_contract']['package_versions']
    installed = {name: importlib.metadata.version(name) for name in expected}
    if installed != expected:
        raise ValueError(f'Environment differs from archived sham. Expected {expected}, installed {installed}')
    subprocess.run([sys.executable, '-m', 'pip', 'check'], cwd=ROOT, check=True)
    subprocess.run(['git', 'diff', '--quiet'], cwd=ROOT, check=True)
    subprocess.run(['git', 'diff', '--cached', '--quiet'], cwd=ROOT, check=True)
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('plan', 'canary', 'remaining'), default='plan')
    parser.add_argument('--submit', action='store_true')
    parser.add_argument('--available-ksu', nargs=2, type=float, metavar=('FA32', 'NY83'),
                        help='Override balances in a read-only plan')
    parser.add_argument('--retry', type=int, help='Use a new numbered suite after inspecting a failed attempt')
    args = parser.parse_args(argv)
    if args.submit and (args.stage == 'plan' or args.available_ksu is not None):
        parser.error('Select --stage canary or --stage remaining and use live balances to submit')
    if args.retry is not None and args.retry < 1:
        parser.error('--retry must be positive')

    suite = p.suite_path(args.retry)
    if any(ch in str(suite) for ch in ',\n\r'):
        raise ValueError('Suite path contains a delimiter unsupported by qsub')
    source = theta.suite_path(1)
    gate, _, _ = dose.load_reference(source)
    archives = {history: alpha.archive_summary(history) for history in p.HISTORIES}
    jobs = p.jobs()
    for job in jobs:
        p.archived_sham(job, archives[job['history']])
    old, canary = None, None
    if args.stage == 'remaining':
        old, canary = validate_canary(suite, archives)
        jobs = old['jobs'].copy()
    first = 1 if args.stage == 'remaining' else 0
    stop = 1 if args.stage == 'canary' else len(jobs)
    count = stop - first
    balances, snapshots = (live_balances(count) if args.available_ksu is None else
                          (dict(zip(p.PROJECTS, args.available_ksu)), {}))
    allocation = allocate_projects(jobs[first:stop], balances)
    jobs[first:stop] = allocation
    reservations = {proj: round(sum(job['project'] == proj for job in allocation) * dose.RESERVATION_KSU, 3)
                    for proj in p.PROJECTS}
    overview = {'stage': args.stage, 'new_trajectories': count, 'cohort_size': len(jobs), 'reused_shams': count,
                'estimated_ksu_at_historical_runtime': round(count * HISTORICAL_KSU_PER_RUN, 3),
                'resources_per_worker': dose.RESOURCES, 'suite': str(suite), 'suite_exists': suite.exists(),
                'projects': {project: {'jobs': sum(job['project'] == project for job in allocation),
                                       'available_ksu': balances.get(project), 'reserved_ksu': reservations[project]}
                             for project in p.PROJECTS}}
    if canary is not None:
        overview['validated_canary'] = canary
    print(json.dumps(overview, indent=2), flush=True)
    if not args.submit:
        print('Dry run. Submit the canary first, then release the remaining jobs after the technical audit.')
        return 0

    commit = check_login(gate)
    if old is None:
        suite.mkdir()
        for name in PREREQUISITES:
            shutil.copy2(source / name, suite / name)
    elif commit != old['commit']:
        raise ValueError('Use the same checkout as the canary')

    with (suite / '.submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if old is not None and json.loads((suite / 'submission.json').read_text()) != old:
            raise ValueError('Submission changed while auditing the canary. Inspect recorded job IDs.')
        allocation_by_stage = {} if old is None else old['allocation_by_stage'].copy()
        allocation_by_stage[args.stage] = {'available_ksu': balances, 'account_snapshot': snapshots,
                                         'reserved_ksu': reservations}
        manifest = {'jobs': jobs, 'protocol': p.PROTOCOL, 'commit': commit, 'code_sha256': p.code_hashes(),
                    'mechanism_sha256': dose.mechanism_hashes(), 's0_sha256': gate['sha256'],
                    'allocation_by_stage': allocation_by_stage}
        if canary is not None:
            manifest['validated_canary'] = canary
        dispatch(suite, manifest, first, stop)
    if args.stage == 'canary':
        retry = '' if args.retry is None else f' --retry {args.retry}'
        print(f'After the canary exits: python3 -u {Path(__file__).resolve()}{retry} --stage remaining')
    else:
        print(f'After all runs finish: python3 -u {ROOT}/experiments/l23net_analysis/analyze_l23net_sst_restoration.py "{suite}"')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
