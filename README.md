# ternary-snn-taum-study

Does the membrane time constant **tau_m** change the accuracy of the ternary MTJ-inspired spiking network
(Drexel group, `ternary_mtj/thmtj.py`), and why does accuracy rise and then saturate as the magnetic
anisotropy of the device grows? The design is pre-registered: read **`protocol/protocol.pdf`** first.

> **Status (1 Dec 2026).** Protocol v0.2 is a draft, not frozen, and no confirmatory run has been made.
> Gates G0 to G3 are done and the exploratory tau_m sweep (50 ps to 5 ns, 78 runs) is finished.
> Everything below is **exploratory**: validation accuracy only, one learning rate, fixed thresholds, 10 epochs,
> 5 seeds per arm (12 for tau_m = 350, 503.8, 800, 2000 ps). It points to hypotheses; it does not confirm any.

## Why this exists: the five tasks from the professor

This repository is the work behind task 1 and part of task 2 (Dr. Dhritiman Bhattacharya, Rowan ECE; collaborators at Drexel build the ternary MTJ spiking neuron).

| # | Task | Where it stands |
|---|---|---|
| 1 | Does the membrane time constant tau_m change the network's accuracy? | **Done, exploratory.** Yes below about 800 ps; flat above it (see Main findings). Not confirmed: protocol not frozen, no confirmatory runs. |
| 2 | Why does ternary-SNN accuracy rise, then saturate, as magnetic anisotropy grows (Joy's result)? | **Partly.** The tau_m sweep reproduces rise-then-saturate and gives a candidate mechanism (leak time lengthens with anisotropy, accuracy stops depending on it above about 800 ps). Linking tau_m to anisotropy rests on the macrospin estimate, not on Joy's data. Needs her accuracy-vs-anisotropy numbers and which device parameters she varied. |
| 3 | An unfinished sentence from the professor about how "dynamics change for the same device and the ..." | **Waiting on the professor** to finish the sentence. |
| 4 | Literature survey of magnetism-related spiking networks | **Not started.** |
| 5 | An SNN model built from the time-constant literature (per-layer or heterogeneous tau, electric-field-tunable tau, fewer neurons if the neuron is reconfigurable) | **Not started.** The sweep gives the baseline to compare against. |

## Main findings (exploratory)

1. **Low tau_m costs accuracy.** tau_m of 200 ps and below is worse than the 503.8 ps reference in every seed. The 50 ps arm is also unstable and may be undertrained.
2. **Accuracy converges at about 800 ps and above.** 800 ps, 2 ns, 3 ns and 5 ns agree within about 0.1-0.3 pp; the knee lies between 503.8 and 800 ps (800 ps beats 503.8 ps by +0.39 pp, 95 % CI +0.13 to +0.64).
3. **No window effect.** Nothing changes past the 2.5 ns input window (hypothesis H6 not supported in 2-5 ns).
4. **Empirical relation.** Accuracy = A - B (dt/tau_m)^p with A = 95.48 %, B = 3.77 pp, p = 1.59 (95 % bootstrap 1.30-1.86), dt = 100 ps (see "Empirical relation between accuracy and tau_m" below). Accuracy is within 0.5 pp of the plateau from about 350 ps and within 0.1 pp from about 1 ns; leak time alone costs only about 0.3 pp at the 503.8 ps reference.
5. **Caveat on regime.** Layer-1 neurons fire on about 93 % of neuron-steps in every arm after training, so the network is near saturation; the tau_m effect is for this regime only. Thresholds cannot simply be raised to test this: the membrane potential is clamped at +-0.999, so a threshold of 1.0 or more never fires (see the saturation checks below). Lowering firing inside the trainable window barely helps: with thresholds up to 0.96 / 0.99 layer-1 firing after training is still 0.88-0.89, so training drives the network to near-saturation whatever the threshold.

## Results by arm

Validation accuracy, final epoch. "Gain" is the mean same-seed difference from the 503.8 ps arm.

| tau_m (ps) | seeds | validation accuracy (%) | sd | gain over 503.8 ps (pp) |
|---:|---:|---:|---:|---:|
| 50 | 5 | 81.65 | 5.26 | -13.37 |
| 100 | 5 | 92.49 | 1.28 | -2.54 |
| 200 | 5 | 94.19 | 0.29 | -0.84 |
| 350 | 12 | 94.97 | 0.28 | -0.06 |
| 503.8 | 12 | 95.03 | 0.36 | reference |
| 800 | 12 | 95.42 | 0.21 | +0.39 |
| 1200 | 5 | 95.29 | 0.20 | +0.26 |
| 2000 | 12 | 95.51 | 0.29 | +0.48 |
| 3000 | 5 | 95.42 | 0.42 | +0.39 |
| 5000 | 5 | 95.43 | 0.30 | +0.40 |

## Checks that came first

| Check | Result |
|---|---|
| **G0** replication, README build | Final-epoch test accuracy 95.27 % vs the authors' 95.22 %. Best-epoch 95.45 % vs 95.89 %: a narrow miss on the pre-set +-0.3 pp rule, kept as "not passed" until a stricter test is run. |
| **G0**, committed code (negative threshold 1.6) | Mostly fails to learn (65 % final test accuracy, 1 of 5 seeds learned, no negative spikes). The README build reproduces the paper; the committed code does not. The cause is now clear: 1.6 is above the membrane clamp of 0.999, so negative spikes are impossible. |
| **G1** neuron unit test | `leak()` and `integrate()` match Joy's closed forms to machine precision; tau_r(J) within 1-3 % of her fits; free-decay tau fits 523 ps (repo uses 503.8 ps). alpha x tau_leak is 5.0-5.7 ps. |
| **G2** shuffled labels | 9.2-11.5 % in all 6 runs: chance, no label leakage. |
| **G3** seed noise (503.8 ps, 10 seeds) | 95.20 +- 0.22 %, no failed seeds; pooled sd about 0.31 pp. Agrees with the sweep reference (p 0.44). The 503.8 ps sweep arm is bit-identical to G0 for the same seeds. |
| **Saturation check** (both thresholds x1.5 and x2, tau 503.8/800/2000 ps, 5 seeds, 30 runs) | **All 30 runs dead**: zero spikes from epoch 1, loss stuck at ln 10, accuracy 9.87 %. Thresholds of 1.0 or more can never fire because the membrane is clamped at +-0.999. The x1.0 baseline matches the sweep. Output: `results/stats_sat.txt`. |
| **Untrained firing vs threshold** (`runner/probe_init.py`, `results/probe_init.txt`) | Layer-1 firing at initialisation falls smoothly from 0.91 (k = 0.5) to 0.69 (k = 1.0, the sweep), 0.51 (k = 1.1) and 0.25 (k = 1.2), then drops to zero at k = 1.25 (positive threshold 1.0). Negative spikes need a negative threshold below 0.999, i.e. k below about 1.1. |
| **Saturation check 2** (`jobs/sat2.csv` via `runner/make_sat2.py`: both thresholds x1.1 = 0.88/0.99, or positive threshold only 0.96/0.9; tau 503.8/800/2000 ps; seeds 0-2; 18 runs) | Layer-1 firing 0.93 -> 0.88-0.89, so the saturation is not a threshold artefact. **Positive-only raise (0.96/0.9):** same shape, plateau kept (800 vs 503.8 ps +0.52 pp, 2000 vs 503.8 ps +0.48 pp, n = 3, CI includes 0) and accuracy 0.3-0.7 pp higher than at 0.8/0.9 in 8 of 9 pairs (96.1 % at 800 ps). **Both x1.1 (0.99 negative threshold, just under the 0.999 clamp):** unstable, 3 of 9 runs collapsed or dipped (85.5 and 81.4 % at 2000 ps, 91.6 % at 503.8 ps); read as instability, not a tau_m effect. Output: `results/stats_sat2.txt`. **Follow-up (5 seeds, tau 800 ps, `jobs/today.csv`):** positive threshold 0.88 gives 95.10, 0.96 gives 95.98, against 95.53 at 0.8; see item 1 under Science. |

## Statistics

Scripts in `runner/`, outputs in `results/`. Caveats: 5-12 seeds, validation set, exploratory.

* **Sweep, 5 seeds** (`stats_sweep.py`): 50, 100 and 200 ps are below the reference in 5 of 5 seeds each; only 50 ps survives Holm correction. Over 350 ps to 5 ns accuracy drifts up by +0.48 pp per decade (95 % CI +0.28 to +0.68).
* **12 seeds** (`stats_more.py`): 800 ps is above 503.8 ps by +0.39 pp (Holm p 0.020, 10 of 12 seeds); 2000 ps by +0.48 pp (Holm p 0.008); 350 and 503.8 ps are indistinguishable (-0.06 pp); 800 and 2000 ps are equivalent within +-0.3 pp. The 800 ps edge is smaller on the fresh seeds 5-11 (+0.30 pp) than on seeds 0-4 (+0.51 pp).
* **Curve fit** (`fit_tau_curve.py`, `plot_fit.py`): the power law beat an exponential and a leak-factor form; details in the next section.
* **Correlations** (`corr_sweep.py`): accuracy follows tau_m below 800 ps (rho +0.81) and not on the plateau (+0.12). Output-layer firing and negative-spike share rise with tau_m. Within an arm no run statistic predicts accuracy convincingly. Train minus validation accuracy is about +0.6 pp at every tau_m. Correlation only; tau_m drives all of these.
* **Predictions written before the extra seeds**: 800 vs 503.8 ps about +0.3 pp (observed +0.39), 800 vs 2000 ps under 0.3 pp (held), 350 vs 503.8 ps unresolved (held), seed sd 0.3-0.4 (observed 0.21-0.36). The case where the edge vanishes did not occur.

Caveats that matter: validation accuracy is measured on a fixed 10k hold-out of a 50k training split (the authors train on 60k).

## Empirical relation between accuracy and tau_m

Over the ten sweep arms (50 ps to 5 ns) validation accuracy is described well by

```
accuracy(tau_m) = A - B * (dt / tau_m)^p ,   dt = 100 ps
A = 95.48 %  [95.38, 95.59]     B = 3.77 pp  [3.18, 4.43]     p = 1.59  [1.30, 1.86]
```

(95 % bootstrap intervals over seeds.) A is the plateau, the accuracy of a network that does not leak; the second term is the penalty for leaking, which grows as the neuron forgets faster. This is a description of this sweep, **not a physical law**.

**How it was obtained.** Three forms were fitted to the ten arm means by weighted least squares (weights 1/SEM^2, per-arm sd floored at 0.15 pp; 12 seeds on 350, 503.8, 800 and 2000 ps, 5 seeds elsewhere), compared by AICc, and the intervals come from resampling seeds within each arm 2000 times.

| form | weighted RSS | AICc | max abs residual (pp) |
|---|---:|---:|---:|
| exponential A - B exp(-tau/t0) | 26.1 | 19.6 | 9.06 |
| leak factor A - B (1 - beta)^p, beta = exp(-dt/tau) | 16.1 | 14.7 | 6.06 |
| **power law A - B (dt/tau)^p** | **9.6** | **9.6** | **2.44** |

| tau_m (ps) | dt/tau_m | penalty (pp) | model (%) | observed (%) | residual (pp) |
|---:|---:|---:|---:|---:|---:|
| 50 | 2.000 | 11.38 | 84.09 | 81.65 | -2.44 |
| 100 | 1.000 | 3.77 | 91.70 | 92.49 | +0.79 |
| 200 | 0.500 | 1.25 | 94.22 | 94.19 | -0.03 |
| 350 | 0.286 | 0.51 | 94.96 | 94.97 | +0.01 |
| 503.8 | 0.198 | 0.29 | 95.19 | 95.03 | -0.16 |
| 800 | 0.125 | 0.14 | 95.34 | 95.42 | +0.08 |
| 1200 | 0.083 | 0.07 | 95.40 | 95.29 | -0.12 |
| 2000 | 0.050 | 0.03 | 95.44 | 95.51 | +0.07 |
| 3000 | 0.033 | 0.02 | 95.46 | 95.42 | -0.04 |
| 5000 | 0.020 | 0.01 | 95.47 | 95.43 | -0.04 |

From 200 ps up every residual is within 0.16 pp, below the 0.22 pp binomial noise of one validation score. Figure 7 shows the fit.

**What it implies.** Shortest tau_m that stays within a given penalty of the plateau (95 % bootstrap in brackets): within 1.0 pp, 230 ps [202, 265]; within 0.5 pp, 356 ps [297, 447]; within 0.3 pp, 491 ps [392, 657]; within 0.1 pp, 978 ps [713, 1519]. At the 503.8 ps reference the penalty is 0.29 pp [0.19, 0.43], in line with the measured 0.3-0.5 pp gap to the 800-5000 ps arms and with the knee bootstrap (350, 503.8 or 800 ps).

**Caveats.**

* Valid from 100 ps to 5 ns only. The 50 ps arm sits 2.4 pp below the curve (unstable, seeds from 75 to 89 %, possibly undertrained at 10 epochs) and 100 ps sits 0.8 pp above it. Do not extrapolate below 100 ps.
* p of about 1.6 lies between linear and quadratic in the leak rate (the interval excludes 1 clearly and 2 narrowly). It is not a mechanism. The exact discrete-time leak factor beta fits worse, so the dependence is not simply through beta.
* A, B and p belong to this network and these settings (thresholds 0.8 / 0.9, learning rate 1e-3, 10 epochs, T = 25, static MNIST). Raising the positive threshold to 0.96 gave about 0.3-0.7 pp more at every tau_m (3 seeds), so A is not a property of the neuron.
* Exploratory: the form was picked from three candidates after seeing the data. **Held-out test (`jobs/today.csv`, `results/prediction_heldout.txt` committed before the runs, `results/stats_today.txt`):** predicted 93.50 % at 150 ps and 95.30 % at 700 ps; observed 93.34 % [91.85, 94.84] (sd 1.2, seeds 91.4-94.6) and 95.20 % [94.96, 95.44]. Both within the pre-registered +-0.5 pp, so the test passed. Two arms, 5 seeds each; the 150 ps arm is noisy. The relation is still a description for 100 ps-5 ns, not a law.
* Link to anisotropy is not established. If anisotropy lengthens tau_leak as 1/(alpha (1 - Ku1/Kc)), the relation predicts accuracy rising steeply and then saturating with anisotropy, the shape the professor asked about (task 2). Whether Joy's data has that shape is unknown until we have it.

Reproduce: `python runner\fit_tau_curve.py ledger\runs` (model comparison, `results/fit_tau_curve_12seeds.txt`) and `python runner\plot_fit.py ledger\runs figures` (figure 7 and the thresholds, `results/fit_derived.txt`). The two bootstrap runs use different random streams, so their intervals differ in the second decimal; the numbers above are from `plot_fit.py`.

## Figures

Regenerate figures 1-4 with `python runner\plot_sweep.py ledger\runs figures`, figures 5-6 with `python runner\plot_heatmaps.py ledger\runs figures`, figure 7 with `python runner\plot_fit.py ledger\runs figures`, and figure 8 with `python runner\plot_arch4.py ledger\runs figures`.

**1. Accuracy against tau_m.** One dot per seed; rises steeply, then levels off between about 500 and 800 ps.

![Accuracy vs tau_m](figures/fig1_accuracy_vs_tau.png)

**2. Learning curves.** Short time constants learn more slowly; the long ones converge together.

![Learning curves](figures/fig2_learning_curves.png)

**3. Paired gain over the 503.8 ps reference.** 200 ps is clearly worse; beyond 503.8 ps the gains are small.

![Paired gain over reference](figures/fig3_paired_gain.png)

**4. Every run so far.** Shuffled labels sit at chance, the committed upstream code mostly fails to learn, the README build and seed-noise runs agree.

![All runs](figures/fig4_all_runs.png)

**5. Correlations.** Heat maps of Spearman correlations between accuracy and run statistics: all runs (left) and within each arm with tau_m removed (right).

![Correlations](figures/fig5_correlations.png)

**6. Heat map by tau_m and epoch.** Mean validation accuracy over training; long time constants reach high accuracy early, short ones are still behind at epoch 10.

![Heat map by tau_m and epoch](figures/fig6_heatmap_tau_seed.png)

**7. Empirical fit.** Accuracy against tau_m with the fitted curve A - B (dt/tau_m)^p, its 95 % bootstrap band and the residuals. Valid from 100 ps to 5 ns.

![Empirical fit](figures/fig7_empirical_fit.png)

**8. Neuron count.** Accuracy against hidden-neuron count at tau_m 503.8 and 2000 ps. Halving the neurons costs nothing detectable; a quarter costs 0.3-1.5 pp; an eighth costs about 3.5 pp.

![Neuron count](figures/fig8_neuron_count.png)

## Time-constant model experiments (task 5, in progress)

Done: experiment 1 (layer hierarchy) and experiment 4 part 1 (neuron count at fixed tau). Not built yet: experiment 2 (heterogeneous tau in a layer) and experiment 3 (trainable per-neuron tau, 503.8-5000 ps).

Runner options added without touching upstream: `runner/arch.py` sets tau_m per layer (`--tau-layers a,b,c`, layer 1 / layer 2 / output); `runner/selftest_arch.py` checks it. Planned, one at a time, 5 seeds each, thresholds 0.8 / 0.9: (1) layer hierarchy, (2) heterogeneous tau inside a layer, (3) trainable per-neuron tau limited to 503.8-5000 ps (the range an electric field could set through the anisotropy), (4) neuron count: hidden sizes 128/64 down to 16/8, fixed vs trainable tau. Experiment 4 combined with experiment 3 (trainable tau at reduced neuron counts) is what answers the professor's question (can a tunable neuron do the same job with fewer neurons).

**Experiment 1, layer hierarchy** (`runner/make_arch1.py`, `runner/stats_arch1.py`, `results/stats_arch1.txt`; validation, final epoch; tau in ps for layer 1 / layer 2 / output):

| arm | validation accuracy (%) | sd |
|---|---:|---:|
| uniform 503.8 | 95.02 | 0.45 |
| uniform 1200 | 95.29 | 0.20 |
| uniform 5000 | 95.43 | 0.30 |
| up 503.8 / 1200 / 5000 | 94.94 | 0.25 |
| down 5000 / 1200 / 503.8 | 95.32 | 0.63 |

No hierarchy effect is detectable. Up minus down is -0.38 pp (95 % CI -1.03 to +0.26, 1 of 5 seeds above). Each layered arm behaves like the uniform arm of its **first-layer** tau: up matches uniform 503.8 (-0.08 pp), down matches uniform 5000 (-0.10 pp). Only up against uniform 5000 stands out (-0.49 pp, 0 of 5 seeds above, uncorrected exact p 0.062, the smallest possible with 5 seeds). Suggestive that the first layer's tau matters more than the output layer's; not established. With 5 seeds only differences of about 0.4 pp or more are detectable. Seeds 0-4 are paired with the existing uniform arms.

**Experiment 4, neuron count at fixed tau** (`runner/make_arch4.py`, `runner/stats_arch4.py`, `runner/plot_arch4.py`, `results/stats_arch4.txt`, figure 8; validation, final epoch, seeds 0-4; 128-64 arms are the existing sweep arms):

| hidden | neurons | parameters | tau 503.8 ps | tau 2000 ps |
|---|---:|---:|---:|---:|
| 128-64 (upstream) | 192 | 109386 | 95.02 (sd 0.45) | 95.61 (0.32) |
| 64-32 | 96 | 52650 | 94.93 (0.38) | 95.46 (0.25) |
| 32-16 | 48 | 25818 | 94.69 (0.32) | 94.14 (0.39) |
| 16-8 | 24 | 12786 | 91.44 (1.12) | 92.26 (0.46) |

* **Halving the neurons (192 to 96) costs nothing detectable**: -0.10 pp at 503.8 ps (CI -1.12 to +0.92) and -0.15 pp at 2000 ps (CI -0.74 to +0.44).
* With the longer tau the 96-neuron network (95.46 %) is level with the 192-neuron reference at 503.8 ps (95.02 %): +0.44 pp, CI -0.25 to +1.12, 4 of 5 seeds. A lead, not a result.
* **A quarter (48 neurons) costs 0.3 pp at 503.8 ps and 1.5 pp at 2000 ps; an eighth (24) costs about 3.5 pp** and has the largest seed spread. The capacity limit for this task lies between 48 and 96 hidden neurons.
* **The benefit of a longer tau does not carry down the sizes**: +0.59 and +0.53 pp at 192 and 96 neurons, reversed at 48 neurons (-0.54 pp, 0 of 5 seeds, uncorrected p 0.034), undetermined at 24 (+0.82, CI -0.96 to +2.60). No monotone trend; the 48-neuron reversal is unexplained and should not be over-read.
* **What it says for the professor's question**: a fixed longer tau lets a network of half the size match the reference, so there is room for about a factor of two on this task. Whether a neuron whose tau is set per neuron by an electric field can cut the count further is NOT tested: that is experiment 3. MNIST is easy; harder tasks would move the capacity limit. 5 seeds, no multiple-comparison correction, smallest exact sign-flip p 0.0625.

![Neuron count](figures/fig8_neuron_count.png)

## Physics behind the tau_m arms (`physics/`)

* `macrospin_tau.py`: LLG macrospin; tau_leak ~ 1 / (alpha (1 - Ku1 / K_c)), K_c about 5.6e5 J/m^3.
* `fit_tau_vs_ku1.py`: fit the leak constant from a mumax3 `table.txt`.
* `Ku1_tau_sweep.mx3`: mumax3 sweep over Ku1. **Untested above Ku1 = 2.5e5**; needs a fast GPU (gate G1b).

Damping alpha covers tau_m at or below 503.8 ps; anisotropy only lengthens it above 503.8 ps. See protocol rows 6, 10, 11, 13-17.

## Setup (Windows, PowerShell)
```powershell
git clone --recurse-submodules https://github.com/SKBiswas1998/ternary-snn-taum-study
cd ternary-snn-taum-study
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install numpy
```
Upstream (`upstream/mtj`, pinned submodule) is used verbatim: `runner/core_loader.py` slices out the neuron and
network classes and only overrides `THRESHOLD`, `NEG_THRESHOLD`, `TAU_LEAK_PS` before the model is built.

## Running
```powershell
python runner\selftest.py                       # runner checks; must pass
python runner\make_jobs.py g0                   # also: g2, g3, explore, ext, more
python runner\launch.py jobs\g0.csv --workers 3
python runner\collect.py                        # merge ledger and print summary
python runner\g1_neuron_check.py upstream\mtj\ternary_mtj\thmtj.py "<folder with LIF_equation_current_1>"
```
Job sets: `g0` replication (10), `g3` seed noise (10), `g2` shuffled-label control (6), `explore` tau_m sweep
50-1200 ps x 5 seeds (35), `ext` tau_m = 2, 3, 5 ns x 5 seeds (15, tests the 2.5 ns window, hypothesis H6), `more` seeds 5-11 on tau_m = 350, 503.8, 800, 2000 ps (28).
All except `g0` use the README build (negative threshold 0.90). `launch.py` is resumable: finished (arm, seed)
pairs are skipped. About 45 min per run with 3 workers on an i7-10510U, 8 GB; close other apps first
(about 0.85 GB per worker). To stop the laptop sleeping overnight see `powercfg /change standby-timeout-ac 0`.

## Rules the code enforces
* Test accuracy is computed only in phase `confirm` (once, final epoch) and phase `G0` (every epoch, to
  replicate the authors' best-test-epoch protocol). Exploratory and control phases use validation only.
* `collect.py` never prints test accuracy for `confirm` (blinding).
* Same seed gives the same initial weights and data order in every arm (paired design).
* Reserved seeds: explore/G0 0-4, G3 100-109, tune 200-201; confirm seeds are drawn at freeze.
* Finished runs are never re-run (diverged runs count as failures); crashes may be re-run.

## Layout
`protocol/` protocol source and PDF (v0.2) | `runner/` training, job generation, collection, G1 check |
`jobs/` job CSVs | `ledger/` one JSON per run and logs | `figures/` plots (fig1-8) | `results/` statistics and fit outputs | `physics/` macrospin and mumax3 scripts | `upstream/mtj` pinned upstream code.

## What is left to do

Ordered by what to do first. "You" is Shuvankar; "laptop" is the machine in `C:\snn\ternary-snn-taum-study`.

### First thing next session (housekeeping)
1. Commit and push everything: `git add -A`, commit, `git push`. Many files are still uncommitted (README, figures 5-6, results, scripts, `ledger/runs` seeds 5-11). Commit message ends with the two trailer lines the assistant gave you.
2. Do not leave this README open in VS Code with unsaved edits: it was overwritten by an old buffer three times. Close it without saving if it asks.
3. Restore the laptop sleep settings (the runs are done): `powercfg /change standby-timeout-ac 30` (adjust to taste).

### Science, in priority order
1. **Threshold sensitivity (done at 800 ps, 5 seeds, `results/stats_today.txt`).** Positive threshold 0.8: 95.53; 0.88: 95.10 (sd 0.48); 0.96: 95.98. 0.96 minus 0.80 = +0.45 pp [-0.05, +0.96], 5/5 seeds above, exact p 0.0625 (the minimum possible at n = 5). 0.88 minus 0.80 = -0.43 [-0.97, +0.10]. Not monotone, one tau, so a lead, not a result. Open decision: keep 0.8/0.9 as primary and add 0.96 as a second arm in the confirmatory runs (to discuss with Dr. Bhattacharya).
2. **Stricter G0 replication.** Unmodified upstream script, negative threshold 0.90, seed 42, 60k training images, test accuracy every epoch. Do this whatever the sweep says; the runner is the main suspect for the 0.4 pp gap to the authors' best-epoch number.
3. **Joy's data (task 2).** Email Joy for the accuracy-vs-anisotropy numbers and which device parameters she varied. Then map each tau_m arm to an anisotropy value (protocol v0.2 mapping) and check that the shape matches.
4. **Finish task 3.** Ask the professor to complete the sentence about dynamics changing "for the same device and the ...".
5. **Gate G1b.** Run mumax3 at Ku1 = 3, 4, 5e5 on the lab RTX 3050 machine (untested above 2.5e5). Also check `MTJ_resistance.m` for a suspected factor-of-two error.
6. **Protocol v0.3.** Record G0-G3 and the sweep results; fix row 6 (alpha x tau_leak range 5.0-5.7 ps); add a rule for non-learning seeds; per-arm learning-rate tuning; power numbers; leak-type switch and T parameter in the runner; a T = 50 control and a linear-leak arm; pre-register the next held-out predictions (for example tau_m = 250 and 1500 ps; 150 and 700 ps already passed). Then freeze.
7. **Confirmatory runs after freeze.** 12 seeds per arm, confirm seeds drawn at freeze, heavy part on Kaggle. Test accuracy is read once, final epoch. Nothing above counts as confirmed until this is done.
8. **Longer training for 50 ps** (it may simply be undertrained at 10 epochs).

### Writing and literature
9. **Literature survey (task 4):** magnetism-related spiking networks (MTJ, skyrmion and magnetic-domain-wall neurons, spin-orbit-torque LIF devices); one table: device, neuron type, time constant, tuning knob, task, accuracy.
10. **SNN model from time-constant literature (task 5):** experiment 1 (layer hierarchy) and the fixed-tau part of experiment 4 (neuron count) are done, see above. Next: experiment 2 (heterogeneous tau in a layer) and 3 (trainable per-neuron tau, 503.8-5000 ps), run at 96, 48 and 24 hidden neurons against the fixed-tau arms. The seven time-constant papers are not in the Project yet; the design should be checked against them.
11. **Email drafts:** one to Joy (data request, item 3) and one to the professor (item 4, plus a short summary of the findings above).

### Open questions
* Which build produced the authors' published number (README build vs committed code)?
* Does the knee between 503.8 and 800 ps survive other thresholds and learning rates?
* Is the 800 ps edge real? It shrank from +0.51 pp (seeds 0-4) to +0.30 pp (fresh seeds 5-11); the confirmatory run settles it.

### Do not touch
* `E:\PhD\Papers\Journal Paper on SNN` (the existing journal paper) stays unedited.
