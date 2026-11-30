"""Deliver the 0.4 V/m arm after checking exact prestimulation replay."""

import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import hydra

from experiments.l23net_analysis import alpha_field_on_protocol as p
from experiments.l23net_analysis import theta_frequency_protocol as theta
from experiments.l23net_analysis.analyze_l23net_dose_response import read_spikes
from experiments.l23net_analysis.analyze_l23net_repeatability import prestimulation_hash
from experiments.l23net_analysis.r1_protocol import save_json
from experiments.l23net_analysis.replay_validation import canonical_json_sha256
from experiments.l23net_analysis.run_l23net_no_field_replay import _replay_contract, run_replay
from experiments.l23net_analysis.run_l23net_repeatability import audit_build
from experiments.l23net_analysis.run_l23net_s1 import FieldProtocol
from experiments.l23net_analysis.run_l23net_theta_frequency import validate_configuration as validate_theta


def validate_configuration(cfg, size):
    if cfg.analysis.arm != p.ARM:
        raise ValueError('The alpha field-on runner delivers only the planned 0.4 V/m alpha arm')
    return validate_theta(cfg, size)


def validate_worker(cfg, size, history_seed):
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
        validate_configuration(cfg, comm.size)
        history_seed = cfg.env.online.l23net_history_seed
        sham, archived_build = None, None
        if comm.rank == 0 and cfg.analysis.mode != 'debug':
            sham = validate_worker(cfg, comm.size, history_seed)
            archived_build = {'structure_sha256': sham['structure']['global_sha256'],
                              'build_sha256': sham['build_audit']['invariant_sha256']}
        run_replay(cfg, validator=validate_configuration, report_name=p.REPORT, trace_name=p.TRACE,
                   build_audit=lambda env, conf: audit_build(env, conf, history_seed, archived_build),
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
