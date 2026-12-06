# Same Electric Field, Different Neurons

This example compares reconstructed human L2/3, younger L5, and older L5 pyramidal cells under a uniform tissue electric field. It uses matched sham simulations to measure transmembrane polarization and a separate four-cell protocol to measure circuit dipoles, local extracellular potentials, and spiking. The two L5 variants share the same reconstructed pyramidal morphology and differ in their published intrinsic parameters. The L2/3 comparison varies both morphology and biophysics.

[Measurements and validation report](REPORT.md)

## Set up the models

Run the following commands from the repository root with Python 3.10, a C/C++ toolchain, and Open MPI available. Rendering videos also requires FFmpeg with the H.264 encoder `libx264`.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r examples/requirements.txt
python -m pip check
export MAIN_PATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export L23NET_MECHANISM_PATH="$MAIN_PATH/.build/l23-l5-mechanisms"
mkdir -p "$L23NET_MECHANISM_PATH" results/human_l5_field_response/validation
(cd "$L23NET_MECHANISM_PATH" && nrnivmodl "$MAIN_PATH/setup/circuits/L23Net/mod")
python -m setup.circuits.HumanL5.assets \
  | tee results/human_l5_field_response/validation/mechanism-audit.json
```

The installer fetches the original `L5Circuit/default_circuit` tree at commit `20223b6f30b038e38b3e8edc4eabbadb36a88d9d` into `.build/human-l5-model`. Set `HUMAN_L5_MODEL_DIR` or `env.circuit.model_path` to use another checkout at the same revision. The installer records the individual SHA-256 values for the 17 NMODL sources. All match the NeuroStimEnv L23Net sources byte for byte. The corresponding ModelDB snapshot is `82cdd91bc93942ba19315371330a2412e064baf5`. The files within the two original default-circuit directories match apart from two GitHub-only Finder metadata files. [Upstream model and license](https://github.com/agmccrei/HumanL5Circuit_AGM2022/tree/20223b6f30b038e38b3e8edc4eabbadb36a88d9d) · [ModelDB 267587](https://modeldb.science/267587)

The upstream checkout includes GPL-3.0 and the morphology provenance in its source files. The adapter loads the pinned files and creates namespaced HOC definitions to avoid collisions with L23Net and between L5 variants. The NeuroStimEnv branch carries the adapter, acquisition instructions, and analysis code. Keep the upstream license and morphology attribution with any redistribution of the model sources. The paper describes the intrinsic variants and their experimental basis. [Guet-McCreight et al., Cerebral Cortex](https://doi.org/10.1093/cercor/bhac348)

## Validate and run the isolated models

```bash
result=results/human_l5_field_response
python -m examples.human_l5_field_response.validate --output "$result/validation"
python -m examples.human_l5_field_response.run --stage pilot --output "$result"
python -m examples.human_l5_field_response.run --stage all --output "$result"
```

The validator uses independent, unmodified upstream HOC symbols as the L5 reference. It checks geometry, section and mechanism parameters, unstimulated voltage, and somatic voltage during a −400 pA, 1 s step. It also checks the uniform field sign, paired voltages before field onset, and the complex 10 Hz response at 0.025 and 0.0125 ms. The predeclared convergence threshold is 0.15 µV plus 5% of the fine-grid gain.

For the 80 Hz convergence check, set `reference_frequency_hz` to `80` in a copy of `protocol.json` and pass that file to `validate --config`. The configuration used for the reported run is stored in `validation/high-frequency/protocol.json` under the result directory.

`protocol.json` sets the fixed integration step, recording interval, temperature, peak field, frequencies and angles. The isolated cells use their native rotations in a shared x–z coordinate system, at 34 °C with steady intrinsic dynamics, no network conductances and no random input. The field stage uses the same signed extracellular coupling and left-boundary stimulation convention as the online environment. Voltages and fast transmembrane current in nA are sampled every 0.25 ms in the default protocol.

- **A** applies 0.2 V/m peak at 10 Hz in shared +z. The soma is sampled at its midpoint. Proximal apical and basal sites are the segments nearest 100 µm of somatic path distance. The distal apical site is nearest 85% of each cell’s maximum apical path distance. The recorded distances and physical coordinates are saved for each model.
- **B** rotates the field through 0°, 45°, 90°, 135°, and 180°. Zero follows the vector from soma to the centroid of compartments in the distal tenth of the apical path range. The rotation plane also contains the projection of shared +x perpendicular to that vector. The analysis fits both a pure axial cosine and the complex response to both in-plane components.
- **C** returns to shared +z at 2, 5, 10, 20, 40 and 80 Hz, with extra 0.1 and 0.4 V/m runs at 10 and 40 Hz. Each run settles for 750 ms with field off and discards at least three complete field cycles and 300 ms after onset. Harmonic regression over five subsequent cycles estimates amplitude and signed phase lag against the applied waveform. A positive lag means the fitted response follows the field.

The pilot runs A for all three cells. The sweep reuses those results and writes each additional condition atomically. Rerunning the same command in the same result directory skips matching completed conditions. A longer sham is shared across durations from the same initial conditions. Case metadata records the model, location, waveform, timestep, code revision, runtime and peak worker RSS. The`*-failures.json` files record failed conditions. Use`--workers 1` to reduce peak memory.

## Run the online networks

The circuit registry accepts `env=hl23net` or `env=hl5net`. Select `env.circuit.variant=younger` or `env.circuit.variant=older` for L5. With `experiment.debug=true` the default L5 circuit has one cell per population. With `experiment.debug=false` it uses 700 pyramidal, 150 SST/Martinotti, 100 PV/basket and 50 VIP cells. `env.circuit.population_sizes` overrides those sizes. The full configuration includes the original cell placement, rotation distributions, recurrence, tonic inhibition and background generators. Set `env.circuit.published_input=true` to enable the separately scheduled orientation-dependent afferent stimulus from the source model.

On Linux, point NEURON at the Open MPI library loaded by mpi4py if the runtime requires explicit library selection.

```bash
export MPI_LIB_NRN_PATH="$(ldconfig -p | awk '/libmpi\.so[. ]/ && !found { print $NF; found=1 }')"
python -m examples.human_l5_field_response.network --mode validate \
  --model l5-younger --output "$result/validation"
mpiexec -n 2 python -m examples.human_l5_field_response.network --mode validate \
  --model l5-younger --output "$result/validation"

for model in l23 l5-younger l5-older; do
  python -m examples.human_l5_field_response.network --model "$model" \
    --output "$result/network"
done

python -m examples.human_l5_field_response.network --mode smoke --profile intermediate \
  --model l5-younger --output "$result/validation"
mpiexec -n 2 python -m examples.human_l5_field_response.network --mode smoke --profile full \
  --model l5-younger --duration-ms 2 --output "$result/validation"
```

The 40-cell intermediate and 1,000-cell full modes are construction and stepping checks. Experiment D deliberately uses a four-cell motif with published synaptic parameters on its five edges. It turns off stochastic background activity, retains native tonic inhibition, and delivers identical 0.001 µS somatic excitatory synapses to pyramidal cells on a 10 Hz schedule. The 0.2 V/m, 10 Hz field starts at 250 ms. Observation windows preserve membrane and synaptic state. Sham and active recordings are paired at the same structural seed. The optional`--drive current-step` run uses matched IClamp input for exploratory comparison. Absolute dipoles from that mode depend on the injected current and return-path convention.

The online field sets`φ = −E · (r − r₀)`at the modeled tissue. The mV conversion uses 10⁻³ when positions are in µm and fields are in V/m. Dipoles use nA·µm and the local probe measures neuronal extracellular potential in mV. The reported EEG in V comes from a four-sphere projection of neuronal dipoles. The L5 source is on the radial axis at 77,200 µm with the published L5 conductivities. The L2/3 source remains at 78,200 µm. The local LFP probe is a point sample at the modeled layer center. These recordings include neural responses to the applied field. Direct pickup by recording electrodes, amplifier effects and volume-conducted stimulation artifacts are outside the simulated measurement.

L5 enables independent, explicitly seeded exponential random streams on the actual stochastic synaptic targets. L23Net offers the same opt-in via `env.online.reproducible_synapses`. Repeatability tests use the same MPI rank layout and seed. The original random placement procedure may draw different circuits across rank counts. Two processes reporting the same NEURON rank cause an initialization error. [NeuroStimEnv stochastic synapse issue](https://github.com/chirathyh/neurostimenv/issues/7)

## Generate figures, movies, and browser data

```bash
python -m examples.human_l5_field_response.render --results "$result" --network-movie
python -m unittest discover -s tests -v
```

`--figures-only` skips the FFmpeg exports. The renderer uses the complete default scientific grid and shares the light palette and NeuroStimEnv wordmark with the BallAndStick and four-cell L23Net examples. The movies show measured steady-cycle samples. The morphology y dimension is projected out, all cells share the same physical scale, and the full and short movies share a signed µV color scale. The displayed playback factor changes with frequency. The social clip uses a subset of the measured conditions. The browser JSON includes the model, field vector, magnitude, frequency, anatomical sites, measured cycle samples and source NPZ reference.

| Location under the result directory | Contents |
| --- | --- |
| `validation/` | Mechanism hashes, direct-reference and convergence checks, online consistency reports and smoke summaries |
| `raw/` | Shared sham traces, geometry, measured data by condition, and full segment currents for A |
| `network/` | Matched time series, local potentials, EEG, dipoles, representative voltages, spikes and metrics |
| `isolated_summary.json` | Protocol, per-site gains and phases, directional fits and provenance across A–C |
| `deliverables/` | PNG and PDF panels, high-quality MP4, short MP4, preview GIF, browser JSON and optional network MP4 and GIF |

Publishable descriptions should refer to the named model variants and their measured simulation responses. The shared L5 morphology helps isolate the effect of differing model parameters as a group. Attributing a response to a particular channel would require a controlled parameter intervention or ablation. The four-cell results describe an explicit small-circuit motif under fixed input and field.
