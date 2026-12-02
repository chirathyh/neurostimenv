"""Restore SST-linked conductances in a running, input-matched L23Net episode."""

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
    from mpi4py import MPI
    import numpy as np

    from env.models.neuron.networkenv_online import canonical_fixed_step_boundary
    from experiments.l23net_analysis import alpha_field_on_protocol as alpha
    from experiments.l23net_analysis import dose_response_protocol as dose
    from experiments.l23net_analysis import sst_restoration_protocol as p
    from experiments.l23net_analysis import theta_frequency_protocol as theta
    from experiments.l23net_analysis.replay_validation import canonical_json_sha256
    from experiments.l23net_analysis.r1_protocol import save_json
    from experiments.l23net_analysis.run_l23net_alpha_field_on import audit_build
    from experiments.l23net_analysis.run_l23net_no_field_replay import _replay_contract, _validate_configuration, run_replay
    from experiments.l23net_analysis.run_l23net_s1 import FieldProtocol
    from setup.circuits.L23Net.background_history import validate_history_seed
except Exception as exc:
    rank = os.environ.get('OMPI_COMM_WORLD_RANK', 'unknown')
    print(f'SST restoration worker import failed on rank {rank}: {exc!r}', file=sys.stderr, flush=True)
    raise


def validate_configuration(cfg, size):
    analysis = cfg.analysis
    if (analysis.condition != 'mdd' or not cfg.env.simulation.MDD or analysis.arm != 'sham' or
            not cfg.env.ts.apply or cfg.env.network.tstart != 0 or cfg.env.network.v_init != -80):
        raise ValueError('Expected the MDD circuit and the archived zero-amplitude field path')
    validate_history_seed(cfg.env.online.get('l23net_history_seed'))
    common = copy.deepcopy(cfg)
    common.analysis.condition = 'reference'
    common.env.simulation.MDD = False
    common.env.ts.apply = False
    validated = _validate_configuration(common, size)
    timing = tuple(float(analysis[key]) for key in ('duration_ms', 'window_ms', 'excluded_ms',
                                                    'stim_start_ms', 'stim_stop_ms', 'ramp_ms'))
    if analysis.mode == 'debug':
        total, window, excluded, start, stop, ramp = timing
        if (analysis.require_full_network or not cfg.experiment.debug or size > 2 or
                not 0 <= excluded < start < stop < total or not 0 < ramp < (stop - start) / 2 or
                any(t % window for t in (excluded, start, stop))):
            raise ValueError('Debug requires a reduced <=2-rank network with aligned observation boundaries')
    elif (analysis.mode != 'restoration' or cfg.experiment.seed not in p.SEEDS or not analysis.restore_inhibition or
          cfg.experiment.debug or not analysis.require_full_network or size != 624 or
          dict(analysis.expected_population_sizes) != dose.POPULATIONS or timing != dose.TIMING_MS):
        raise ValueError('Expected the frozen full-network SST restoration protocol')
    for time, _ in p.schedule(*timing[3:]):
        canonical_fixed_step_boundary(time, float(cfg.env.network.dt), name='restoration update')
    return validated


def validate_worker(cfg, size):
    from experiments.l23net_analysis.analyze_l23net_dose_response import read_spikes
    from experiments.l23net_analysis.analyze_l23net_repeatability import prestimulation_hash

    suite = Path(str(cfg.analysis.restoration_suite)).resolve()
    folder = Path(str(cfg.experiment.dir)).resolve()
    manifest, gate, _ = p.check_manifest(suite)
    job = next((row for row in manifest['jobs'] if row['name'] == folder.name), None)
    if (job is None or folder.parent != suite or not job.get('submission_attempted') or
            cfg.experiment.seed != job['seed'] or cfg.analysis.history != job['history'] or
            cfg.env.online.l23net_history_seed != job['history_seed'] or
            Path(str(cfg.analysis.s0_gate)).resolve() != suite / 's0_gate.json'):
        raise ValueError('Worker settings differ from the planned sham replay')
    theta.validate_contract(_replay_contract(cfg, size), gate, job['seed'])
    source, sham = p.archived_sham(job, alpha.archive_summary(job['history']))
    if prestimulation_hash(source / p.TRACE, sham) != sham['window_protocol']['prestimulation_eeg_dipole_sha256']:
        raise ValueError('Archived sham EEG/dipole prefix differs from its recorded hash')
    read_spikes(source, sham)
    return sham


def restoration_targets(mdd, reference):
    """Only the conductances changed by the inherited MDD intervention."""
    targets = {}
    for key in reference['connected_pairs']:
        start = mdd['synaptic_gmax'][key]
        stop = reference['synaptic_gmax'][key]
        if start != stop:
            targets[f'synapse/{key}'] = [start, stop]
    for pop, sections in reference['tonic_g_s_per_cm2'].items():
        for group, stop in sections.items():
            start = mdd['tonic_g_s_per_cm2'][pop][group]
            if start != stop:
                targets[f'tonic/{pop}/{group}'] = [start, stop]
    if any(not 0 <= start < stop for start, stop in targets.values()):
        raise ValueError('Restoration requires conductances reduced from their reference values')
    return targets


def bind_parameters(network, targets):
    """Collect rank-local live handles and their exact initialized values."""
    bindings = {key: [] for key in targets}

    def add(key, target, attribute):
        start, stop = targets[key]
        initial = float(getattr(target, attribute))
        if not np.isclose(initial, start, atol=1e-15, rtol=1e-12):
            raise ValueError(f'Unexpected initial conductance for {key}: {initial} versus {start}')
        bindings[key].append((target, attribute, initial, stop))

    post_by_section = {}
    for name in network.population_names:
        for cell in network.populations[name].cells:
            post_by_section.update((section.name(), name) for section in cell.allseclist)
            for group in ('somatic', 'basal', 'apical'):
                key = f'tonic/{name}/{group}'
                if key in targets:
                    for section in getattr(cell.template, group):
                        for segment in section:
                            add(key, segment, 'g_tonic')

    sst = network.populations['HL23SST']
    first, stop = int(sst.first_gid), int(sst.first_gid + sst.POP_SIZE)
    for connection in network._hoc_netconlist:
        if first <= int(connection.srcgid()) < stop:
            synapse = connection.syn()
            post = post_by_section[synapse.get_segment().sec.name()]
            key = f'synapse/HL23SST:{post}'
            if key in targets:
                add(key, synapse, 'gmax')
    return bindings


class LiveRestoration:
    """Add conductance changes to this network's existing fixed-step callback."""

    def __init__(self, environment, cfg, bindings):
        self.network = network = environment.network
        self.comm = environment.comm
        self.entries = [entry for group in bindings.values() for entry in group]
        self.plan = p.schedule(cfg.analysis.stim_start_ms, cfg.analysis.stim_stop_ms, cfg.analysis.ramp_ms)
        self.dt = float(network.dt)
        self.steps = [round(time / self.dt) for time, _ in self.plan]
        self.next_update = 0
        self.updates = []
        self.final_mdd_count = None
        self.total_ms = float(cfg.analysis.duration_ms)
        self.original_advance = network.advance_online
        network.advance_online = self.advance

    def apply_next(self):
        time, fraction = self.plan[self.next_update]
        for target, attribute, mdd, reference in self.entries:
            if fraction == 0:
                value = mdd
            elif fraction == 1:
                value = reference
            else:
                value = mdd + fraction * (reference - mdd)
            setattr(target, attribute, value)
            if float(getattr(target, attribute)) != value:
                raise RuntimeError(f'Restoration parameter readback differed at {time:g} ms on rank {self.comm.rank}')
        count = self.comm.reduce(len(self.entries), op=MPI.SUM, root=0)
        if self.comm.rank == 0:
            self.updates.append({'time_ms': time, 'fraction': fraction, 'verified_parameters': count})
            if fraction in (0., 1.):
                print(f'Conductance fraction {fraction:g} at {time:g} ms. Verified {count} live parameters.', flush=True)
        self.next_update += 1

    def advance(self, *, stop_ms, before_advance=None):
        stop_step = round(stop_ms / self.dt)

        def pending():
            return self.next_update < len(self.steps) and self.steps[self.next_update] < stop_step

        def restore_then_advance(time):
            if pending() and self.network.current_step_index == self.steps[self.next_update]:
                self.apply_next()
            if before_advance is not None:
                before_advance(time)

        callback = restore_then_advance if pending() else before_advance
        result = self.original_advance(stop_ms=stop_ms, before_advance=callback)
        if pending():
            raise RuntimeError('A scheduled conductance update was missed')
        if stop_ms == self.total_ms:
            if any(float(getattr(target, attribute)) != mdd for target, attribute, mdd, _ in self.entries):
                raise RuntimeError('Original conductances were not restored throughout recovery')
            self.final_mdd_count = self.comm.reduce(len(self.entries), op=MPI.SUM, root=0)
        return result

    def close(self):
        if self.original_advance is not None:
            del self.network.advance_online
            self.original_advance = None
            self.entries.clear()


class RestorationProtocol(FieldProtocol):
    stage_names = ['excluded', 'baseline', 'restoration', 'recovery']

    def __init__(self, cfg, sham, rank):
        self.spike_file = None
        self.live = None
        self.sham = sham
        self.replay_checked = False
        if rank == 0:
            super().__init__(cfg)

    def prepare(self, environment, cfg):
        audit = audit_build(environment, cfg, cfg.env.online.l23net_history_seed, self.sham)
        comm = environment.comm
        failed = comm.bcast(bool(audit['errors']) if comm.rank == 0 else None, root=0)
        if failed or not cfg.analysis.restore_inhibition:
            return audit
        targets = None
        if comm.rank == 0:
            import pandas as pd
            from experiments.l23net_analysis.run_l23net_g1b import expected_parameters

            workbook = ROOT / 'setup/circuits/L23Net/Circuit_param.xls'
            tables = pd.read_excel(workbook, sheet_name=None, index_col=0)
            targets = restoration_targets(audit['expected_parameters'], expected_parameters(tables, False))
        targets = comm.bcast(targets, root=0)
        bindings = bind_parameters(environment.network, targets)
        counts = comm.gather({key: len(group) for key, group in bindings.items()}, root=0)
        self.live = LiveRestoration(environment, cfg, bindings)
        if comm.rank == 0:
            totals = {key: sum(row[key] for row in counts) for key in targets}
            if ((cfg.analysis.require_full_network and not all(totals.values())) or
                    not all(any(key.startswith(prefix) and count for key, count in totals.items())
                            for prefix in ('tonic/', 'synapse/'))):
                audit['errors'].append('Incomplete SST synaptic or tonic restoration coverage')
            audit['restoration_targets'] = {key: {'mdd': start, 'reference': stop, 'count': totals[key]}
                                            for key, (start, stop) in targets.items()}
        return audit

    def action(self, index):
        request = super().action(index)
        if self.sham is not None and index * self.window == self.start:
            checkpoint = json.loads((Path(str(self.cfg.experiment.dir)) / p.REPORT).read_text())
            if checkpoint['completed_simulated_ms'] != self.start or checkpoint['errors']:
                raise ValueError('Expected an audited checkpoint at restoration onset')
            alpha.verify_replay(self.sham, checkpoint)
            if self.decision != self.sham['window_protocol']['decision']:
                raise ValueError('The eligibility or zero-field assignment differs from the archived sham')
            self.replay_checked = True
            print('Matched sham EEG, dipole and spikes verified through 28 s.', flush=True)
        return request

    def summary(self):
        return {**super().summary(), 'restoration_protocol_sha256': canonical_json_sha256(p.PROTOCOL),
                'archived_replay_checked_before_restoration': self.replay_checked,
                'conductance_updates': [] if self.live is None else self.live.updates,
                'final_mdd_parameter_count': None if self.live is None else self.live.final_mdd_count}

    def close(self):
        super().close()
        if self.live is not None:
            self.live.close()


@hydra.main(version_base=None, config_path='../../configs', config_name='config')
def main(cfg):
    comm = MPI.COMM_WORLD
    try:
        validate_configuration(cfg, comm.size)
        sham = None
        if comm.rank == 0:
            print(f'SST restoration imports and configuration ready on {comm.size} ranks.', flush=True)
            if cfg.analysis.mode != 'debug':
                sham = validate_worker(cfg, comm.size)
                print('Archived sham files verified. Rebuilding matched MDD circuit.', flush=True)
        protocol = RestorationProtocol(cfg, sham, comm.rank)
        run_replay(cfg, validator=validate_configuration, report_name=p.REPORT, trace_name=p.TRACE,
                   build_audit=protocol.prepare, window_protocol=protocol, abort_on_failure=True,
                   scope='Acute combined SST synaptic and tonic conductance restoration at zero electric field.',
                   limitations=['Direct parameter intervention in L23Net. Four structures with two OU histories.',
                                'Acute reachability pilot with ideal neural-only EEG.'])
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
