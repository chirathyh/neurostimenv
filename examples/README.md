# Closed-loop examples you can run on a laptop

Can a small controller learn to steady a rhythm in a simulated neuron? In these examples, a small artificial neural network chooses a sinusoidal electric field to reduce an imposed 10 Hz rhythm in a biophysical simulation. Each walkthrough explains the experiment, the comparison, and how to read the generated figures and replays.

| Example | What the controller measures | What you can explore |
| --- | --- | --- |
| [One BallAndStick neuron](ball_and_stick/) | The 10 Hz component of somatic membrane voltage | How feedback chooses a phase, when to apply sham, and why adding a weaker field helps |
| [Four L23Net cortical cells](l23net_four_cell/) | The 10 Hz component of the circuit dipole along cortical depth | How the same controller uses a circuit-level measurement and how to replay the individual morphologies |

[Human cortical field response](human_l5_field_response/) compares L2/3 and two published L5 pyramidal variants under matched sham and fixed fields. It also includes the L5 model installer and online network validation.

Both examples run on one CPU process. The controller makes one choice per 800 ms of simulated time. It observes the first 300 ms with the field off, applies its action for 400 ms, and then gives the model 100 ms of field-free recovery. NEURON advances on a finer fixed time step throughout. The artificial network trains from its own measured rewards and is then frozen for matched comparisons on fresh disturbances.

## Set up from the repository root

Use Python 3.10, a C/C++ toolchain, and Open MPI. On Ubuntu the system packages are `build-essential`, `openmpi-bin`, and `libopenmpi-dev`. To generate MP4s, install FFmpeg with the `libx264` encoder. The simulation and still images work without FFmpeg.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r examples/requirements.txt
python -m pip check
export MAIN_PATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

Follow the BallAndStick walkthrough first to generate a replay quickly. Follow the L23Net walkthrough to compile the existing cortical mechanisms and build the four-cell simulation. Run all commands from the repository root. Choose a fresh output folder on each run. The default `results/` folder is Git-ignored.

The examples use the same tissue-field units and sinusoidal waveform as the framework. To connect a controller to a supported full circuit, see the [online stimulation API](../docs/stimulation.md#apply-an-online-action) and [L23Net quick-start](../Readme.md#quick-start---l23net-tacs).
