# Learning to modulate a cortical rhythm

In this example the artificial network hears a circuit through a single aggregate signal. It learns to choose a sinusoidal electric field that reduces the circuit’s imposed 10 Hz rhythm, then uses fixed weights on disturbances it has never seen.

## Run on a laptop

Complete the [laptop setup](../README.md#set-up-from-the-repository-root). From the repository root, compile the existing L23Net mechanisms in a local build directory and set its path for the simulator.

```bash
export MAIN_PATH="$PWD"
export L23NET_MECHANISM_PATH="$MAIN_PATH/.build/l23net"
mkdir -p "$L23NET_MECHANISM_PATH"
(cd "$L23NET_MECHANISM_PATH" && nrnivmodl "$MAIN_PATH/setup/circuits/L23Net/mod")

python -u -m examples.l23net_four_cell.run \
  --seed 61 --train 120 --held-out 16 --dt-ms 0.1 \
  --output results/l23net_four_cell_control
python -m examples.l23net_four_cell.render results/l23net_four_cell_control
```

The reference run took about 17 minutes before rendering, including nominal calibration and the time-step check. The example uses one MPI rank and runs directly with `python`. Use `--train 8 --held-out 4` and a fresh output folder for a shorter run that exercises the complete workflow. Use `--pilot-only` to measure just the nominal response map, or `--anatomy-only` on the renderer to generate stills from existing recordings.

## The four-cell circuit

The circuit has one pyramidal cell (PYR) and one each of the PV, SST, and VIP interneurons. It retains the reconstructed morphologies, channels, synapse models, and 34 °C setting of L23Net. A fixed wiring motif connects PYR to PV and SST, PV and SST back to PYR, and VIP to SST. The tonic conductances stay in place. A controlled afferent drive is used in place of the stochastic background and scheduled legacy stimuli.

An excitatory synapse on the pyramidal apical dendrite receives one event every 100 ms. Two synaptic weights and two timings half a cycle apart produce large and small rhythms with opposite phases. Event timing and strength are jittered. The setup deliberately stays subthreshold, so the demonstration probes feedback over membrane currents in a quiet circuit. The full L23Net network and its disease comparisons are separate simulations. [L23Net source model and anatomical context](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010986)

## Follow one decision

| Stage | What happens |
| --- | --- |
| Observe · 0–300 ms | Sum the cells’ current dipoles along the cortical-depth axis. Fit a 10 Hz sine and cosine to the last 200 ms with the field off. Send the two scaled coefficients to the MLP. |
| Act · 300–700 ms | Choose sham or a 10 Hz uniform field along depth, with either phase at 0.12 or 0.4 V/m. Ramp the field up and down over 100 ms at each end. Measure the residual 10 Hz dipole amplitude in the central 200 ms while the field is on. |
| Recover · 700–800 ms | Turn the field off and advance the same circuit to the next decision. |

The goal is **0 nA·µm of 10 Hz dipole amplitude**. The two-input, eight-hidden-unit MLP scores each action. During training, exploration provides experience with different fields. The model learns from the decrease in squared amplitude and reuses measured rewards from past actions. The input weight and timing labels are available for the replay. The MLP receives only the two coefficients of the field-free dipole fit.

The pilot measures the response to each nominal input and action. A comparison at 0.025 ms checks that the 0.1 ms run reproduces the ordering of sham and opposite phases, with differences under 10% of the fine-grid sham amplitude for the checked conditions. The final MLP is frozen and compared with sham and a calibrated controller on the same new input sequence. The reference run reduced the mean held-out 10 Hz residual relative to sham and matched the calibrated controller’s actions on all 16 cases. These repeats vary the input history within one circuit seed. They demonstrate acute control of this constructed signal under ideal measurements.

## Read the video panels

| Panel | How to read it |
| --- | --- |
| Circuit Disturbance Type | The current synaptic input’s strength and timing. The tick train shows the incoming 10 Hz events. |
| MLP input and target (a 10 Hz depth dipole) | The top trace shows the rolling two-cycle fit of the combined depth dipole. The held-out video overlays sham in red. The teal bracket and `z` arrow group the four source cells and mark the axis. |
| MLP action (Uniform electric field) | The field applied to the modeled tissue, measured in V/m. |
| Virtual probe voltage (Extra) | A diagnostic point-probe signal from the same membrane currents, shown as a change in nV. The gold diamond locates the virtual probe. |
| MLP controller | The sine and cosine inputs enter eight hidden units. The output displays one score for each possible action and highlights the choice. |

`four_cell_learning.mp4` shows the morphologies and training. `four_cell_held_out.mp4` shows the frozen controller and sham on matching held-out inputs. `experiment.json` records the response map, checks, actions, and model weights. `replay_traces.npz` contains the measured dipole, field, voltage, and morphology used to make the figures and movies.

### Optional cortical overview

The default replay shows the four morphologies. To include the cortical zoom and DLPFC inset, install the optional rendering dependencies and pass a local FreeSurfer `fsaverage` directory containing `surf/lh.pial` and `label/lh.aparc.annot`.

```bash
python -m pip install nibabel==5.3.2 pyvista==0.46.4 vtk==9.5.2
python -m examples.l23net_four_cell.render results/l23net_four_cell_control \
  --fsaverage /path/to/fsaverage
```

The shaded middle-frontal parcels give approximate dorsolateral prefrontal cortex context. The morphology panels use positions from the simulated circuit in micrometres. The template files can be obtained with MNE’s `fetch_fsaverage` helper. [Template download instructions](https://mne.tools/stable/generated/mne.datasets.fetch_fsaverage.html)
