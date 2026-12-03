# Changelog

Record public framework changes under **Unreleased**, with a link to the relevant pull request. Move those entries into a versioned, dated section when preparing a [release](docs/releases.md).

## Unreleased

### Added

- **Laptop closed-loop tutorials** using an isolated BallAndStick neuron and a four-cell L23Net circuit. Each pairs online contextual-bandit training with a frozen held-out comparison and provides scripts to generate annotated replays locally. [Examples](examples/) · [PR #8](https://github.com/chirathyh/neurostimenv/pull/8)
- **Closed-loop control for L23Net** ([PR #3](https://github.com/chirathyh/neurostimenv/pull/3), merged 3 December 2026). The `OnlineNeuronEnv.step_online(action)` API advances one observation window at a time. Controllers can use the returned EEG and spikes to select the next action while the circuit state and pending events persist across windows.
- **Sinusoidal tACS in a uniform electric field** for online L23Net, with peak tissue-field amplitude in V/m and configurable direction, frequency, and phase. The online point-source option uses microscopic current in mA. Historical pulse workflows and the legacy BallAndStick scripts use `NeuronEnv`. [Stimulation guide](docs/stimulation.md)
- **Fixed-step MPI continuation and windowed recording**, with an optional HDF5 writer for streaming EEG and dipole traces.
- **Four-cell L23Net quick-start and automated simulation checks**, covering serial operation, two-rank MPI stimulation, legacy pulse compatibility, and long-horizon MPI timing. [Example](Readme.md#quick-start---l23net-tacs) · [CI workflow](.github/workflows/tests.yml)
- **Software and paper citation metadata**, including separate BibTeX entries and [`CITATION.cff`](CITATION.cff).
