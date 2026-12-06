# Human L5 circuit integration and field-response results

## Implementation and provenance

The local feature branch starts at NeuroStimEnv `main` revision `9d0d55d96131d379524c10495c1a08c5d0a60293`. The registered L5 builder loads the original default circuit from upstream `20223b6f30b038e38b3e8edc4eabbadb36a88d9d`. The ModelDB reference is `82cdd91bc93942ba19315371330a2412e064baf5`. SHA-256 comparison found all 17 original L5 NMODL sources identical to L23Net. A single mechanism build serves both circuits. The pinned external checkout retains the upstream GPL-3.0 license and morphology provenance. [Source model](https://github.com/agmccrei/HumanL5Circuit_AGM2022/tree/20223b6f30b038e38b3e8edc4eabbadb36a88d9d) · [ModelDB](https://modeldb.science/267587)

The adapter namespaces colliding HOC templates and helper functions, then reuses the online state, stimulation, MPI, and probe implementations. The original full L5 profile uses 700 PYR, 150 SST, 100 PV and 50 VIP cells. Optional per-population dipoles sum back to the circuit dipole. Separate model-specific four-sphere sources project neural dipoles to EEG. The experiment hook attaches controlled inputs before NEURON initializes, while fixed-step windows preserve simulator and synaptic state. The online runner now checks that NEURON and mpi4py agree on the rank layout.

| Revision | Scope |
| --- | --- |
| `20bc607` | L5 asset and circuit integration |
| `f2c23c9` | Isolated-cell validation, pilot and sweep code |
| `a117bf4` | MPI guard, online validation and network recording |
| `57db356` | Matched synaptic inputs, regression checks and rendering |

## Validation

Both L5 variants matched direct upstream HOC loads for geometry and channel-state parameter fingerprints. Their sham and current-step voltage traces matched sample for sample. The −400 pA, 1 s step yielded 3.169 mV of sag in the younger model and 4.623 mV in the older model. The same reconstructed morphology is shared by both. Fixed-step comparisons to 0.0125 ms had worst complex voltage errors of 0.0138 µV at 10 Hz and 0.0530 µV at 80 Hz across all four sites and all three models. Reversing field direction reversed the extracellular voltage gradient exactly.

The younger four-cell L5 network passed serial and true two-rank MPI checks with stochastic background and evoked spikes. At two ranks, sham repeatability, zero-field equivalence and pre-onset pairing were exact. Splitting the active window changed dipole samples by at most 7.82 × 10⁻¹³ nA·µm across components. Live simulations exercised the point-source path, neural LFP, EEG, and sequential construction and cleanup. Matched network runs use per-synapse negative-exponential Random123 streams on the actual LFPy targets. The published channel and synaptic kinetics are preserved. Structural draws can vary with the MPI rank count.

The tested runtime used Python 3.10.22, NEURON 8.2.3, LFPy 2.3, NumPy 1.26.3, SciPy 1.11.4, lfpykit 0.5.1 and Open MPI 5.0.7. The 40-cell younger L5 smoke returned all 400 samples from 10 ms at 0.025 ms. It took 43.0 s on one process with a peak RSS of 222 MiB. The two-rank 1,000-cell younger L5 smoke reached its 480 s execution limit during construction and produced zero of the planned 80 samples. The 40-cell run verifies setup and stepping on a reduced circuit. Full-size numerical and physiological validation remains open.

The local suite passed 44 tests. The L23Net serial and MPI uniform-field smokes, two-rank point-source smoke, and true two-rank 15 s fixed-step regression passed. The BallAndStick and L23Net four-cell quickstarts each produced readable experiment and replay files from eight training and four evaluation decisions. The original four-cell experiment matched the main-branch JSON apart from runtime, and all 125 replay arrays matched exactly. The verification and recovered setup failures are in `validation/quickstart-verification.json` and `validation/attempts.json`.

## A–C — Isolated pyramidal cells

The following are harmonic polarization gains in µV under the same 0.2 V/m peak, 10 Hz +z field. Each value is estimated from the active-minus-sham transmembrane voltage.

| Model | Soma | Proximal apical | Distal apical | Basal | Distal path distance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Human L2/3 | 22.70 | 10.23 | 31.77 | 26.71 | 508.1 µm |
| Human L5 younger | 11.90 | 3.91 | 67.22 | 19.99 | 1,475.7 µm |
| Human L5 older | 12.04 | 4.64 | 54.72 | 19.95 | 1,475.7 µm |

At 10 Hz the L2/3 soma was about 1.9 times as responsive as either L5 soma. The younger and older L5 distal gains were about 2.12 and 1.72 times the L2/3 distal gain. The L5 models used the same distal segment. Their distal phase lags were 31.7° and 24.4°, compared with 2.7° in L2/3. Soma and distal L5 sensitivities were approximately 0.060 and 0.336 mV per V/m for the younger model, and 0.060 and 0.274 mV per V/m for the older model.

**B — Direction.** Across the five morphology-aligned field angles, a pure axial cosine gave normalized complex RMS residuals of 9.9%, 4.8% and 4.8% at the soma for L2/3, younger L5 and older L5. Distal residuals were 9.9%, 2.6% and 2.8%. A cosine plus transverse sine term reduced the errors at both sites below 5 × 10⁻⁷ of the measured RMS. The nonzero transverse contribution explains the deviations from a purely axial model.

**C — Frequency and amplitude.** The highest sampled distal gains occurred at 10 Hz in L2/3 (31.77 µV) and at 5 Hz in both L5 models (74.27 and 56.93 µV). At 80 Hz, the distal gains were 14.81, 16.16 and 15.65 µV. All three somatic curves declined above 5 Hz. Effective sensitivity varied by less than 0.0014% across 0.1, 0.2 and 0.4 V/m at the tested 10 and 40 Hz sites. All 45 isolated-cell conditions completed and remained subthreshold by the recorded spike criterion. The sweep reused the pilot and took 186 s with three workers, with peak recorded worker RSS below 484 MiB.

The between-layer differences combine morphology, recording distance and intrinsic biophysics. Identical morphology makes the between-L5 contrast a comparison of the two parameter sets. Cable filtering, membrane impedance and hyperpolarization-activated current are hypotheses for the frequency and phase differences. Selective conductance swaps and matched-distance or morphology-swap comparisons would distinguish these mechanisms. The observed differences apply to these models and their tested waveforms. [Published L5 model and sag measurements](https://doi.org/10.1093/cercor/bhac348)

## D — Matched four-cell circuits

Each circuit received fixed somatic excitatory synapses, a 0.2 V/m peak 10 Hz field starting at 250 ms, and a matched sham. The network used a single structural seed of 61 and the controlled motif documented in the README. Gains come from the final three cycles. The delta column is the amplitude of the complex active-minus-sham response.

| Circuit | Sham depth dipole (nA·µm) | Active depth dipole (nA·µm) | Delta depth dipole (nA·µm) | Delta neural LFP (nV) |
| --- | ---: | ---: | ---: | ---: |
| Human L2/3 | 0.6416 | 0.7428 | 0.1096 | 0.1878 |
| Human L5 younger | 0.2952 | 0.4665 | 0.1890 | 0.2093 |
| Human L5 older | 0.2868 | 0.4594 | 0.1937 | 0.2178 |

All circuits remained subthreshold. The maximum representative somatic voltage changes occurred in the pyramidal cells at 22.73, 10.88 and 10.76 µV, respectively. The fixed phase increased the 10 Hz depth-dipole gain for all three circuits. Feedback would require a defined control target and a phase-response map with several structural seeds. The secondary animation shows the measured paired network response and local potentials.

An earlier current-step input comparison is preserved separately. Its absolute dipoles reflect the injected current and coordinate-dependent return path. The primary comparison above uses conductance-based synaptic input. The reduction to four cells and the selected motif delimit the circuit-level interpretation.

## Media and reproducibility

The main 1080p MP4 shows the reconstructed cells on the same physical scale, with a common signed polarization scale and visible playback factors. The short MP4, GIF preview, network MP4, scientific PNG/PDF panels and compact browser dataset use measured samples. They can be shared as demonstrations of the named simulation models, field protocol and recording sites, with the publication and model attribution carried alongside them. The network demonstration represents this input, seed and motif.

The exact commands and their configuration live in [the example README](README.md). Raw runs and the complete provenance are in `results/human_l5_field_response/raw`, `results/human_l5_field_response/network` and `results/human_l5_field_response/validation`. The export directory is `results/human_l5_field_response/deliverables`.
