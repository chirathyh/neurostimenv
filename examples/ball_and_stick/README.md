# Learning to steady the voltage at one neuron’s soma

A tiny artificial neural network makes a simple decision. After seeing a few cycles of a voltage wobble, it chooses a sinusoidal field that can counter the wobble in a simulated BallAndStick neuron. The target is **zero amplitude of the 10 Hz component** of somatic membrane voltage.

## Run the original example

Complete the [laptop setup](../README.md#set-up-from-the-repository-root) and run these commands from the repository root. The cell uses NEURON’s built-in mechanisms. The 240-decision run takes about a minute on the development laptop before rendering.

```bash
python -m examples.ball_and_stick.run \
  --seed 61 --training-decisions 240 --evaluation-decisions 48 \
  --output results/ballnstick_control
python -m examples.ball_and_stick.render results/ballnstick_control
```

Use `--summary-only` on the renderer to make the summary figure without encoding movies. Use `--calibrate-only` on the simulation to print the nominal disturbance-by-action response map.

## From a voltage wobble to a field choice

1. **Disturb the cell.** The model has a Hodgkin–Huxley soma and one apical cable, integrated at 0.0625 ms and 6.3 °C. A soma current clamp provides the 10 Hz disturbance. Each decision draws one of four conditions, crossing large or small input with two timings half a cycle apart. Modest variations in current and phase make each decision a fresh measurement.
2. **Read the soma.** During the 300 ms field-free window, the last 200 ms supply a fit to a constant plus a 10 Hz sine and cosine. The two fitted coefficients, scaled by the calibrated field response, are the controller’s inputs. Together they encode how large the rhythm is and when it peaks.
3. **Pick a field.** The MLP has two inputs, eight hidden units, and one reward score per action. The original actions are sham and a 0.4 V/m axial tissue field at either of two opposite phases. A choice is applied for 400 ms with 100 ms ramps at each end. The observed amplitude in the central 200 ms supplies the reward, followed by 100 ms of recovery with the field off. Cell state carries across decisions.
4. **Learn from the outcome.** During training the contextual bandit sometimes explores. It adjusts the score of the selected action toward the observed reward and revisits a measured outcome from each action it has tried. The reward is the reduction in squared 10 Hz voltage amplitude, normalized by the squared field-only response at 0.4 V/m. The same score is used across the disturbance types.

The final network is frozen for 48 disturbances from a separate random stream. A fresh cell runs the same disturbance sequence for each comparator. Sham turns the field off. Fixed-phase control applies the same preselected active field throughout, so one timing can oppose the disturbance while the other reinforces it. The report also includes random actions, the untrained MLP, and a comparator based on calibrated field responses.

## Give the controller a finer dose

The original phase choices can cancel a large disturbance. For a small disturbance, either phase at 0.4 V/m can leave more 10 Hz voltage than sham. The second experiment adds both phases at **0.112 V/m**. This weaker field opens a useful choice for each small disturbance. The nominal action map checks this before learning starts.

```bash
python -m examples.ball_and_stick.run \
  --two-dose --seed 117 --training-decisions 720 --checkpoint-decisions 240 \
  --evaluation-decisions 48 --output results/ballnstick_two_dose
python -m examples.ball_and_stick.render results/ballnstick_two_dose
```

To reproduce the dose comparison, run the 720-decision command with and without `--two-dose` for seeds `117`, `317`, and `517`, using a fresh output folder each time. The two menus receive matching training and held-out inputs for each seed. The 240- and 720-decision controllers are evaluated on the same 48 disturbances. In the reference runs, the weaker field improved control of small inputs and the 240-decision checkpoint already made the same held-out choices as the final model. The seeds vary the disturbances and initialization of the learner around one canonical cell model.

## Read the replay and results

- `learning_replay.mp4` shows the current disturbance, cell voltage, field action, and MLP weights as decisions unfold. Field arrows show the applied drive and membrane colors show voltage changes around rest.
- `matched_disturbances.mp4` compares the frozen MLP and the fixed-phase controller on the same inputs. The green marker indicates a measured residual within 5 µV of the zero-amplitude target. This threshold is a display convention.
- `control_results.png` summarizes learning, held-out residuals, and which actions the MLP selected. `experiment.json` and `replay_traces.npz` hold the measured outcomes, model weights, and recorded movie samples.

The task uses direct soma voltage and an isolated cell with a controlled current drive. Change the available doses or disturbance strengths to explore how the attainable residual depends on the actuator. For a measurement that combines multiple cells, continue to the [four-cell L23Net example](../l23net_four_cell/).
