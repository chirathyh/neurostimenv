"""Deliver the 0.4 V/m arm after checking exact prestimulation replay."""

import copy
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

try:
    import hydra

    from experiments.l23net_analysis import alpha_field_on_protocol as p
    from experiments.l23net_analysis import dose_response_protocol as dose
    from experiments.l23net_analysis import theta_frequency_protocol as theta
    from experiments.l23net_analysis.r1_protocol import save_json
    from experiments.l23net_analysis.replay_validation import canonical_json_sha256
    from experiments.l23net_analysis.run_l23net_g1b import construction_audit
    from experiments.l23net_analysis.run_l23net_no_field_replay import _replay_contract, _validate_configuration, run_replay
    from experiments.l23net_analysis.run_l23net_s1 import FieldProtocol
    from setup.circuits.L23Net.background_history import validate_history_seed
except Exception as exc:
    rank = os.environ.get('OMPI_COMM_WORLD_RANK', 'unknown')
    print(f'Alpha worker import failed on rank {rank}: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
    raise


def validate_configuration(cfg, size):
    analysis = cfg.analysis
    if (analysis.arm != p.ARM or analysis.condition != 'mdd' or not cfg.env.simulation.MDD or not cfg.env.ts.apply):
        raise ValueError('Expected the 0.4 V/m alpha arm in the MDD uniform-field circuit')
    validate_history_seed(cfg.env.online.get('l23net_history_seed'))
    common = copy.deepcopy(cfg)
    common.analysis.condition = 'reference'
    common.env.simulation.MDD = False
    common.env.ts.apply = False
    result = _validate_configuration(common, size)
    timing = tuple(float(analysis[key]) for key in ('duration_ms', 'window_ms', 'excluded_ms',
                                                    'stim_start_ms', 'stim_stop_ms', 'ramp_ms'))
    if analysis.mode == 'debug':
        if analysis.require_full_network or not cfg.experiment.debug or size > 2:
            raise ValueError('Debug requires a reduced network with at most two ranks')
        total, window, excluded, start, stop, ramp = timing
        if (not 0 <= excluded < start < stop < total or not 0 < ramp < (stop - start) / 2 or
                any(abs(t / window - round(t / window)) > 1e-9 for t in (excluded, start, stop))):
            raise ValueError('Debug epochs and ramps must fit the simulation window grid')
    elif (analysis.mode != 'discovery' or cfg.experiment.seed not in theta.SEEDS or
          cfg.experiment.debug or not analysis.require_full_network or size != 624 or
          dict(analysis.expected_population_sizes) != dose.POPULATIONS or timing != dose.TIMING_MS):
        raise ValueError('Expected the frozen full-network, 624-rank alpha protocol')
    return result


def validate_worker(cfg, size, history_seed):
    from experiments.l23net_analysis.analyze_l23net_dose_response import read_spikes
    from experiments.l23net_analysis.analyze_l23net_repeatability import prestimulation_hash

    suite = Path(str(cfg.analysis.alpha_suite)).resolve()
    directory = Path(str(cfg.experiment.dir)).resolve()
    manifest, gate, _ = p.check_manifest(suite)
    job = next((j for j in manifest['jobs'] if j['name'] == directory.name), None)
    if (job is None or directory.parent != suite or cfg.analysis.history != job['history'] or
            cfg.experiment.seed != job['seed'] or history_seed != job['history_seed'] or
            Path(str(cfg.analysis.s0_gate)).resolve() != suite / 's0_gate.json'):
        raise ValueError('Worker settings differ from the planned archive pair')
    theta.validate_contract(_replay_contract(cfg, size), gate, job['seed'])
    archive = p.archive_pair(job, p.archive_summary(job['history']))
    for folder, report in archive.values():
        if prestimulation_hash(folder / p.TRACE, report) != report['window_protocol']['prestimulation_eeg_dipole_sha256']:
            raise ValueError(f'Archived prestimulation EEG or dipole has changed in {folder}')
        read_spikes(folder, report)
    return archive['sham'][1]


def audit_build(environment, cfg, history_seed, sham):
    """Fingerprint the active build and OU streams with the archive convention."""
    audit = construction_audit(environment, cfg)
    comm = environment.comm
    ranks = comm.gather(getattr(environment.network, 'l23net_background_history', None), root=0)
    if comm.rank != 0:
        return None
    valid = all(row is not None and row['history_seed'] == history_seed and
                row['generator'] == 'Random123' and row['global_index'] == 0 and
                row['ou_sites'] == build['counts']['ou_processes']
                for row, build in zip(ranks, audit['by_rank'], strict=True))
    if not valid or sum(row['ou_sites'] for row in ranks) == 0:
        audit['errors'].append('OU reseeding did not cover all audited background sites')
        return audit
    audit['background_history'] = {'history_seed': history_seed, 'generator': 'Random123',
                                   'global_index': 0, 'stream_sha256': canonical_json_sha256(ranks),
                                   'by_rank': ranks, 'ou_sites': sum(row['ou_sites'] for row in ranks)}
    if sham is not None and any(audit[key] != sham['build_audit'][key]
                                for key in ('invariant_sha256', 'background_history')):
        audit['errors'].append('Rebuilt network or OU streams differ from the archived sham')
    return audit


class AlphaFieldOnProtocol(FieldProtocol):
    def __init__(self, cfg, sham, rank):
        self.spike_file = None
        if rank == 0:
            super().__init__(cfg)
            self.sham = sham
            self.replay_checked = False

    def action(self, index):
        if self.sham is not None and index * self.window == self.start:
            report = json.loads((Path(str(self.cfg.experiment.dir)) / p.REPORT).read_text())
            if report['completed_simulated_ms'] != self.start or report['errors']:
                raise ValueError('Expected a successful prestimulation checkpoint at field onset')
            p.verify_replay(self.sham, report)
            action = super().action(index)
            previous = self.sham['window_protocol']['decision']
            if (self.decision['screen'] != previous['screen'] or not self.decision['baseline_rates_safe'] or
                    self.decision['delivered_arm'] != p.ARM or self.decision['amplitude_v_per_m'] != p.AMPLITUDE):
                raise ValueError('The prospective screen or planned field differs from the archived replay')
            self.replay_checked = True
            return action
        return super().action(index)

    def summary(self):
        return {**super().summary(), 'alpha_protocol_sha256': canonical_json_sha256(p.PROTOCOL),
                'archived_replay_checked_before_field': self.replay_checked}


@hydra.main(version_base=None, config_path='../../configs', config_name='config')
def main(cfg):
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    try:
        if comm.rank == 0:
            print(f'Alpha worker imports and Hydra configuration ready on {comm.size} ranks', flush=True)
        validate_configuration(cfg, comm.size)
        history_seed = cfg.env.online.l23net_history_seed
        sham = None
        if comm.rank == 0 and cfg.analysis.mode != 'debug':
            sham = validate_worker(cfg, comm.size, history_seed)
            print('Archived presimulation controls verified. Starting matched build.', flush=True)
        run_replay(cfg, validator=validate_configuration, report_name=p.REPORT, trace_name=p.TRACE,
                   build_audit=lambda env, conf: audit_build(env, conf, history_seed, sham),
                   abort_on_failure=True, window_protocol=AlphaFieldOnProtocol(cfg, sham, comm.rank),
                   scope='Prespecified field-on alpha screen at 10 Hz and 0.4 V/m in L23Net.',
                   limitations=['Ideal neural-only EEG. Fixed onset phase and one field block.',
                                'Eight archived structures, each with two matched histories.'])
    except Exception as exc:
        traceback.print_exc()
        try:
            directory = Path(str(cfg.experiment.dir))
            directory.mkdir(parents=True, exist_ok=True)
            save_json(directory / f'failure_rank_{comm.rank}.json',
                      {'error': repr(exc), 'traceback': traceback.format_exc()})
        finally:
            if comm.size > 1:
                comm.Abort(1)
        raise


if __name__ == '__main__':
    main()
