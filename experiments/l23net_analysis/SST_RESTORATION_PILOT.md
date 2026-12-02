# L23Net acute SST inhibition restoration pilot

This zero-field positive control measures how much alpha power moves within 20 seconds when L23Net's reduced SST inhibition is restored. The earlier 10 Hz field changed SST spike timing, while its average suppression of alpha outside the carrier was 1.48% and changed direction across input histories.

The four structures are the alternating archived seeds 8711, 8713, 8715 and 8717, each with two existing OU histories. The selection uses seed order. Each trajectory reconstructs its archived MDD sham with the same 624 MPI ranks and checks the raw EEG, dipole and spike fingerprints through 28 s before restoring inhibition. The eight archived shams supply the matched comparisons. The frozen 16-structure Reference60 summary supplies duration-matched spectral targets and reference firing rates.

## Intervention and outcome

Each run uses 1,000 cells, `dt=0.025 ms`, 34 °C, `MDD=true` and `DRUG=false`. The field amplitude is zero throughout. The YAML field arm is `sham`, and the live conductance changes are recorded under `conductance_updates`.

| Epoch | Seconds | Conductances |
|---|---:|---|
| Burn-in | 0–8 | Reduced inhibition, excluded from EEG inference |
| Baseline | 8–28 | Reduced inhibition and the frozen prospective EEG screen |
| Ramp up | 28–29 | Restore the SST-origin recurrent synaptic `gmax` and affected tonic `g_tonic` values |
| Plateau | 29–49 | Hold exact reference values |
| Ramp down | 49–50 | Return to the exact initialized reduced-inhibition values |
| Recovery | 50–60 | Continue with reduced inhibition |

Both ramps sample a raised cosine at 50 ms boundaries and hold each interpolated value until the next update. Recurrent contact and compartment targets come from the audited L23Net workbook interpretation used for G1B. The existing simulator clock, synaptic state, event queues and OU paths continue across each update. All targets are read back on their owning ranks at every update and at the final boundary. The worker compiles the existing mechanisms to shared storage and checks loading on every compute node.

The primary effect is log10(sham power / restoration power) over 29–49 s, integrating 8–9.5 and 10.5–12 Hz with the same EEG filter and Welch settings as the tACS alpha screen. Each structure contributes the mean of its two history contrasts. The pilot reports a paired interval and the exact structure-level sign-flip result. It screens for at least 10% geometric alpha reduction, positive reductions in both histories for at least three structures, positive means in each history, and firing-rate guards. The screening criterion uses practical effects and repeatability. With four structures the smallest one-sided exact p-value is 0.0625.

Full-band theta, alpha and low beta, late and recovery effects, and three-band distance and direction relative to the reference are secondary. The rate guard checks the plateau and recovery means against half the smallest observed reference plateau rate and the existing absolute ceiling for each population. This checks against silencing or runaway firing while allowing a sizable rate reduction from sham. The report supports a mechanism follow-up when the primary screen passes and mean full alpha, reference distance and alignment move in the intended direction. The interpretation applies to acute direct inhibition restoration in the model.

## Run on Gadi

```bash
cd /g/data/ny83/ch9972/NeuroStim/neurostimenv
git switch feature/l23net-sinusoidal-uniform-field
git pull --ff-only origin feature/l23net-sinusoidal-uniform-field
module load python3/3.10.4 openmpi/5.0.5
source /g/data/ny83/ch9972/NeuroStim/bin/activate
python3 -m pip check

SUBMIT="$PWD/experiments/l23net_analysis/nci/submit_l23net_sst_restoration.py"
python3 -u "$SUBMIT"
python3 -u "$SUBMIT" --stage canary --submit
```

The plan reads live project availability in `fa32`, `ny83` order. At 22.68 KSU available in `fa32`, all eight workers can use that project. Each worker requests 624 CPUs, 256 GB and two hours in `normal`. The cohort reserves at most **19.968 KSU** and is estimated to use **13.465 KSU** at the previous alpha study's mean job cost. The canary is one of the eight trajectories.

After the canary finishes and `pbs.out` contains final accounting, audit it and submit the seven remaining workers.

```bash
SUBMIT=/g/data/ny83/ch9972/NeuroStim/neurostimenv/experiments/l23net_analysis/nci/submit_l23net_sst_restoration.py
python3 -u "$SUBMIT" --stage remaining
python3 -u "$SUBMIT" --stage remaining --submit
```

Release depends on technical checks. The canary's effect size does not enter the decision. The seven workers are independent PBS jobs. Keep the checkout and environment stable until all workers finish. The manifest records each submission attempt and job ID.

After all eight jobs exit, run the analyzer and retain the complete suite directory with the per-worker EEG and spike files.

```bash
SUITE=/g/data/ny83/ch9972/NeuroStim/neurostimenv/results/l23net_sst_restoration_v1
python3 -u /g/data/ny83/ch9972/NeuroStim/neurostimenv/experiments/l23net_analysis/analyze_l23net_sst_restoration.py "$SUITE"
```

`pilot_complete` means all technical and accounting checks passed. `analysis.primary.supports_acute_alpha_reachability` and `analysis.supports_mechanism_followup` report the scientific decisions. The signed result is `sst_restoration_summary.json`. `sst_restoration_status.json` also records incomplete results and failed checks. For a failed canary, collect `submission.json`, `job_live.log`, `pbs.out`, `pbs.err` and any `failure_rank_*.json` from its worker directory. A numbered `--retry` uses a separate suite and preserves the original attempt.
