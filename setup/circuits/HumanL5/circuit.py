"""Adapt the published healthy human L5 circuit to LFPy NetworkCell."""

from collections.abc import Mapping
from numbers import Integral
from pathlib import Path
import re
import runpy
from tempfile import TemporaryDirectory

import LFPy
from neuron import h
import numpy as np

from setup.circuits.HumanL5.assets import mechanism_hashes, model_directory
from setup.circuits.mechanisms import load_cortical_mechanisms


POPULATIONS = {"PYR": "HL5PN1", "SST": "HL5MN1", "PV": "HL5BN1", "VIP": "HL5VN1"}
PUBLISHED_COUNTS = {"PYR": 700, "SST": 150, "PV": 100, "VIP": 50}
ROTATIONS = {
    "HL5PN1": {"x": 1.57, "y": 3.72}, "HL5MN1": {"x": 1.77, "y": 2.77},
    "HL5BN1": {"x": 1.26, "y": 2.57}, "HL5VN1": {"x": -1.57, "y": 3.57},
}
L5_SOMA_DEPTH_UM = -2250.0
POPULATION_GEOMETRY = {"radius": 250, "loc": L5_SOMA_DEPTH_UM, "scale": 1400.0, "cap": 350.0}

_TEMPLATE = "NeuroStimEnvL5Template"
_TONIC = "neuroStimEnvL5AddTonicInhibition"
_BACKGROUND = "neuroStimEnvL5CreateArtificialSyn"
_VARIANT_SUFFIXES = {"younger": "y", "older": "o"}


def _load_namespaced_hoc(path: Path, symbols: dict[str, str], required: str) -> None:
    if hasattr(h, required):
        return
    pattern = re.compile(r"\b(?:" + "|".join(symbols) + r")\b")
    source = pattern.sub(lambda match: symbols[match.group()], path.read_text())
    with TemporaryDirectory(prefix="neurostimenv-hoc-") as temp:
        target = Path(temp) / path.name
        target.write_text(source)
        if not h.load_file(str(target)) or not hasattr(h, required):
            raise RuntimeError(f"Unable to load the HOC definition {required} from {path}.")


def prepare_model(model_path=None) -> Path:
    model = model_directory(model_path)
    mechanism_hashes(model)
    load_cortical_mechanisms()
    h.load_file("stdrun.hoc")
    h.load_file("import3d.hoc")
    _load_namespaced_hoc(
        model / "models/NeuronTemplate.hoc", {"NeuronTemplate": _TEMPLATE}, _TEMPLATE,
    )
    helpers = {
        "addTonicInhibition": _TONIC, "createArtificialSyn": _BACKGROUND,
        **{name: f"neuroStimEnvL5{name}" for name in (
            "rotateZ", "position", "position2", "deleteSyn", "distributeSyn", "InitConnections",
        )},
    }
    _load_namespaced_hoc(model / "net_functions.hoc", helpers, _TONIC)
    return model


def _biophysics(model: Path, name: str, variant: str):
    if variant not in _VARIANT_SUFFIXES:
        raise ValueError("L5 variant must be 'younger' or 'older'.")
    suffix = _VARIANT_SUFFIXES[variant] if name == POPULATIONS["PYR"] else ""
    source_name = f"biophys_{name}"
    symbol = f"neuroStimEnvL5Biophys{name}{suffix}"
    _load_namespaced_hoc(model / f"models/{source_name}{suffix}.hoc", {source_name: symbol}, symbol)
    return getattr(h, symbol)


def _cell_arguments(model: Path, name: str, *, dt: float, tstop: float, v_init: float):
    morphology = str(model / f"morphologies/{name}.swc")
    return {
        "morphology": morphology, "templateargs": morphology, "templatename": _TEMPLATE,
        "templatefile": str(model / "models/NeuronTemplate.hoc"),
        "v_init": v_init, "passive": False, "dt": dt, "tstart": 0.0, "tstop": tstop,
        "nsegs_method": None, "pt3d": True, "delete_sections": False,
    }


def isolated_pyramidal_cell(variant: str, *, dt: float, tstop: float, model_path=None):
    """Use the published network's intrinsic cell without network-only conductances."""
    model = prepare_model(model_path)
    name = POPULATIONS["PYR"]
    biophysics = _biophysics(model, name, variant)
    arguments = _cell_arguments(model, name, dt=dt, tstop=tstop, v_init=-80.0)
    arguments["delete_sections"] = True
    cell = LFPy.TemplateCell(**arguments)
    cell.set_rotation(**ROTATIONS[name])
    biophysics(cell.template)
    return cell


def population_counts(args) -> dict[str, int]:
    overrides = args.env.circuit.get("population_sizes")
    counts = overrides if overrides is not None else (
        args.env.debug_n_neurons if args.experiment.debug else PUBLISHED_COUNTS
    )
    if not isinstance(counts, Mapping) or set(counts) != set(POPULATIONS):
        raise ValueError("L5 population sizes must specify PYR, SST, PV and VIP.")
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value < 1
           for value in counts.values()):
        raise ValueError("L5 network population sizes must be positive integers.")
    return {cell_type: int(counts[cell_type]) for cell_type in POPULATIONS}


def _synapse_locations(pre: str, post: str):
    params = {"loc": -2950.0, "scale": 2950.0}
    section = ["dend"]
    distributions = ["uniform"]
    if post == POPULATIONS["PYR"]:
        if pre == POPULATIONS["PYR"]:
            section, distributions = ["apic", "dend"], ["uniform", "halfnorm"]
        elif pre == POPULATIONS["SST"]:
            section = ["apic"]
        else:
            distributions = ["halfnorm"]
    return {
        "section": section, "fun": distributions, "funargs": [params] * len(distributions),
        "funweights": [1.0] * len(distributions),
    }


def _add_published_input(network, stimuli, counts, stimulus_rng, stimulus_seed):
    pyramids = counts["PYR"]
    width = int(pyramids * 42 / 360)
    if width <= 0:
        raise ValueError("The published orientation input requires at least nine pyramidal cells.")
    for cell_type, stimulus in zip(POPULATIONS, stimuli):
        population = network.populations[POPULATIONS[cell_type]]
        indices = np.arange(counts[cell_type])
        center = int(counts[cell_type] * stimulus["Orientation"] / 360)
        envelope = np.exp(-0.5 * ((indices - center) / width) ** 2)
        for gid, cell in zip(population.gids, population.cells):
            jittered = np.maximum(envelope + stimulus_rng.uniform(-0.3, 0.3), 0.0)
            jittered[indices > pyramids * 0.5] = 0.0
            strength = stimulus["loc_num"] * jittered[int(gid) - int(population.first_gid)]
            if strength < 1.0:
                continue
            for index in cell.get_rand_idx_area_norm(section=stimulus["loc"], nidx=int(round(strength))):
                synapse = LFPy.Synapse(
                    cell, idx=index, syntype=stimulus["stim_type"], weight=1,
                    **stimulus["syn_params"],
                )
                synapse.set_spike_times_w_netstim(
                    noise=0.3, start=stimulus["start_time"] + stimulus["delay"]
                    + stimulus_rng.uniform(0.0, stimulus["delay_std"]),
                    number=stimulus["num_stim"], interval=stimulus["interval"], seed=stimulus_seed,
                )


def setup_network(network, args, mpi):
    circuit = args.env.circuit
    counts = population_counts(args)
    variant = str(circuit.variant)
    stimuli = bool(circuit.get("published_input", False))
    motif = circuit.get("motif")
    if motif is not None:
        if not args.experiment.debug or any(count != 1 for count in counts.values()):
            raise ValueError("An explicit L5 motif requires one debug cell per type.")
        motif = {tuple(edge) for edge in motif}
        if any(len(edge) != 2 or edge[0] not in POPULATIONS or edge[1] not in POPULATIONS
               or edge[0] == edge[1] for edge in motif):
            raise ValueError("Each motif edge must connect two distinct L5 cell types.")
        motif = {(POPULATIONS[pre], POPULATIONS[post]) for pre, post in motif}
    if stimuli and counts["PYR"] < 9:
        raise ValueError("The published orientation input requires at least nine pyramidal cells.")
    model = prepare_model(circuit.get("model_path"))
    tables = runpy.run_path(str(model / "net_params.py"))
    rank = int(mpi["RANK"])
    seed = int(mpi["SEED"])
    local_rng = np.random.RandomState(seed + rank)
    stimulus_seed = int(circuit.stimulus_seed) * 10_000
    stimulus_rng = np.random.RandomState(stimulus_seed + rank)
    source_biophysics = {name: _biophysics(model, name, variant) for name in POPULATIONS.values()}

    for cell_type, name in POPULATIONS.items():
        network.create_population(
            name=name, POP_SIZE=counts[cell_type], Cell=LFPy.NetworkCell,
            cell_args=_cell_arguments(model, name, dt=network.dt, tstop=network.tstop, v_init=network.v_init),
            pop_args=dict(POPULATION_GEOMETRY), rotation_args=ROTATIONS[name],
        )
        suffix = name[3:5]
        for cell in network.populations[name].cells:
            noise_seed = int(stimulus_rng.uniform() * stimulus_seed)
            source_biophysics[name](cell.template)
            if circuit.background:
                getattr(h, _BACKGROUND)(noise_seed, cell.template, tables[f"Gou_{suffix}"])
            if circuit.tonic_inhibition:
                tonic = tables[f"Gtonic_{suffix}"]
                apical_tonic = tables["GtonicApic_PN"] if cell_type == "PYR" else tonic
                getattr(h, _TONIC)(cell.template, tonic, apical_tonic)

    if circuit.recurrent:
        for pre in network.population_names:
            for post in network.population_names:
                key = pre + post
                published_probability = tables["connection_prob"][key]
                if motif is not None and (pre, post) in motif and published_probability == 0:
                    raise ValueError(f"No published L5 connection parameters for {pre} to {post}.")
                probability = published_probability if motif is None else float((pre, post) in motif)
                network.connect(
                    pre=pre, post=post, connectivity=network.get_connectivity_rand(
                        pre=pre, post=post, connprob=probability,
                    ),
                    syntype=h.ProbAMPANMDA if pre == POPULATIONS["PYR"] else h.ProbUDFsyn,
                    synparams=tables["syn_params"][key], syn_pos_args=_synapse_locations(pre, post),
                    weightfun=local_rng.normal, weightargs={"loc": 1, "scale": 0}, minweight=1,
                    delayfun=local_rng.normal, delayargs={"loc": 0.5, "scale": 0}, mindelay=0.5,
                    multapsefun=local_rng.normal, multapseargs=tables["mult_syns"][key],
                )
    if stimuli:
        _add_published_input(network, tables["cells_to_stim"], counts, stimulus_rng, stimulus_seed)
