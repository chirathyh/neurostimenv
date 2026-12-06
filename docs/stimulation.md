# Stimulation in human cortical circuits

## Choose the stimulation model

| Use | Environment and settings | Amplitude |
| --- | --- | --- |
| Sinusoidal uniform-field tACS | `OnlineNeuronEnv`, `env.online.stimulation.parameterization=uniform_field` | Peak electric field at the modeled tissue, in V/m |
| Sinusoidal point-source current | `OnlineNeuronEnv`, `env.online.stimulation.parameterization=point_source_current` | Peak microscopic source current, in mA |
| Reproduce a historical pulsed protocol | `NeuronEnv` with the original environment settings and pulse sequence | Microscopic source current, in mA |

The L23Net online configuration defaults to `uniform_field` and the `cortical_depth` direction `[0, 0, 1]`. Existing `NeuronEnv` scripts use their original current-based inputs and electrode placement. Changing `env.online` selects the model when using `OnlineNeuronEnv`. The two amplitude units describe different physical quantities and have no built-in conversion.

## Run a local example

Install the simulation dependencies and compile the L23Net mechanisms using the [README quick-start](../Readme.md#quick-start---l23net-tacs). Then run from the repository root.

```bash
python -m experiments.examples.run_l23net_tacs
mpiexec -n 2 python -m experiments.examples.run_l23net_tacs
mpiexec -n 2 python -m experiments.examples.run_l23net_tacs --parameterization point_source_current
```

The example uses four cells and three consecutive 100 ms windows for baseline, stimulation, and field removal. It checks the requested sine, finite EEG, the exact fixed-step sample times, and extracellular voltage before and after field removal.

## Apply an online action

Construct an `OnlineNeuronEnv` with a resolved `env=hl23net` or `env=hl5net` configuration, `env.ts.apply=true`, and the MPI variables shown in the [L23Net example](../experiments/examples/run_l23net_tacs.py). Call `step_online()` on every rank at each decision. Rank zero supplies the action and receives the observation. Non-root ranks can pass `None`. [L5 model installation, variants and MPI setup](../examples/human_l5_field_response/)

```python
baseline = environment.step_online(None, duration_ms=100.0)
active = environment.step_online(
    {
        "ac_amplitude_v_per_m": 0.2,
        "frequency_hz": 10.0,
        "montage": "cortical_depth",
    },
    duration_ms=100.0,
)
recovery = environment.step_online(None, duration_ms=100.0)
```

Choose window lengths and episode duration that are integer multiples of the fixed integration step. Each observation contains samples on `(start, stop]`, and the applied waveform also includes the left boundary. The same neural and synaptic state continues between decisions. The oscillator phase carries across windows by default. Use `phase_rad` for an explicit phase at a window boundary. Uniform-field actions also support a signed `dc_offset_v_per_m` and a normalized three-component `field_direction` as an alternative to a named montage.

For point-source current, use `{"amplitude_mA": 0.000002, "frequency_hz": 10.0}` with `point_source_current`. The two-number action is available in both modes, with the first entry interpreted in the units from the table. Use the named amplitude for new scripts so the units are evident. Call `environment.close()` on all ranks when the episode ends.

## Model and outputs

For the sinusoidal component, the local field is $\mathbf{E}(t)=E_{\mathrm{AC}}\sin(2\pi f(t-t_0)+\phi)\,\mathbf{d}$, with time in seconds and unit direction $\mathbf{d}$. The uniform field sets each segment's extracellular potential to $V_e(\mathbf{r},t)=-\mathbf{E}(t)\cdot(\mathbf{r}-\mathbf{r}_{\mathrm{ref}})$. The per-cell reference is its segment centroid. This is a local tissue-field approximation. The potential gradient is evaluated over the reconstructed morphologies. Relating the tissue field to scalp current requires a separate head model.

The online EEG is the four-sphere forward model of the network's neural current dipole. It includes neural changes under stimulation and omits direct stimulation pickup. Rank zero receives `eeg_v` in volts, `time_ms`, `dipole_nA_um`, stimulation metadata, and window spikes. For long runs, `env.models.neuron.streaming.OnlineTraceWriter` can append EEG and dipole windows to chunked HDF5 on rank zero. The recording loop keeps the online observation and spike vectors bounded to the current window.
