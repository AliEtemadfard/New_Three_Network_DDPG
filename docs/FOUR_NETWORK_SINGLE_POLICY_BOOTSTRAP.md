# Experiment 1: main-policy bootstrap for both critics

Prepared: 17 November 2026. This is a fresh control for the failed dual-policy
run. It is not a validated performance repair and does not resume the saturated
60k checkpoint.

## The one learning-rule change

Let theta denote the main Actor and eta the independently trained Target Actor.
The original dual-policy mode remains available unchanged as the default config.
This new mode changes only the policy used in the Target Critic's backup:

\[
y_c=\operatorname{sg}[r+\gamma mQ_t(s',a_\theta(s'))],
\]

\[
\boxed{y_t=\operatorname{sg}[r+\gamma mQ_c(s',a_\theta(s'))]}.
\]

Previously the second expression used an action from eta. The two targets now
use independently sampled actions from the same main policy on their respective
independent replay batches. They do not share one realized action sample.
No minimum-Q term is added inside the targets; this is still the original
cross-bootstrap half-MSE semi-gradient learning rule.

Both Actor objectives remain unchanged, on current replay states:

\[
L_\theta=-E_{s\in B_c}\min(Q_c(s,a_\theta),Q_t(s,a_\theta)),
\]

\[
L_\eta=-E_{s\in B_t}\min(Q_c(s,a_\eta),Q_t(s,a_\eta)).
\]

Target Actor still has independently initialized weights, its own Adam, std
head, learning rate and update frequency. It is evaluated separately. Its
actions temporarily do not influence either critic target or data collection.
This isolates the effect of feeding a second policy into the critic feedback
loop from merely training a second Actor.

Collection still uses only the main Actor. Both critic targets are completely
detached. Critic weights remain fixed for Actor gradients while action
derivatives remain live. All four gradients are computed before any Adam step.
There is no Polyak update, entropy bonus, clipping change, Q penalty, learning
rate change or Actor-delay change.

## Matched noise schedule

To avoid adding an unrelated RNG change, Qt's bootstrap keeps the same noise
draw and the same target-side training RNG stream as the original mode; that
noise is now passed to the main Actor instead of Target Actor. The main Actor's
own-objective noise and the Target Actor's own-objective noise are unchanged.
Tests verify that before an update the two modes have identical policy RNG
states, Actor samples/losses and Qc target/loss; only Qt's target/loss differs.

The held-out residual before/after diagnostic follows the selected bootstrap
policy as well. It reuses fixed independent noise draws for its two next-action
samples before and after each update. The old mode's routing is preserved.

This is a same-policy bootstrap control, not a claim of exact seeded equality
with the separate three-network B implementation.

## Identity and configuration

```text
algorithm_variant = four_network_single_policy_bootstrap_min_q_v1
q_objective       = main_policy_cross_bootstrap_semi_gradient_v1
actor_objective   = replay_state_minimum_q_v1
```

The variant and Q-objective must form a validated pair. The original identities
remain supported, but checkpoints cannot be loaded/resumed across these modes.
Saved summaries explicitly record the Actor supplying each critic's bootstrap.

Preset: `configs/four_network/halfcheetah_single_policy_bootstrap.json`.

- Fresh name: `halfcheetah-four-network_single-policy-bootstrap_100k_cuda_20261117_v1`.
- Budget: 100,000 environment steps for the diagnostic pilot, warmup 25,000.
- 75,000 updates per network if the default schedules complete without early stop.
- HalfCheetah-v5, seed 1, four initialization seeds 1001/2001/3001/4001.
- Both Q learning rates 5e-4; both Actor learning rates 2.5e-6; all frequencies 1.
- Architecture [256,256], batch 256, gamma .99 and replay capacity 1,000,000.
- Both policy std settings, evaluation seeds/frequency, saturation guard,
  metrics/checkpoint/diagnostic frequencies and other learning settings match
  the original preset.
- CUDA is explicitly required. Set the device to CPU only if intentionally
  choosing CPU; the default does not silently fall back.

The changed run name, shorter pilot budget, portable output path and explicit
device selection are run metadata/protocol choices. The only changed learning
rule is the Actor supplying Qt's next action.

## Start the pilot

1. Open `notebooks/four_network_single_policy_bootstrap.ipynb`.
2. Restart the kernel and select the GPU Python environment
   `C:/Users/aliet/anaconda3/envs/new-three-network-ddpg-gpu/python.exe`.
3. Run setup, configuration and preflight. Confirm `Resolved device: cuda` and
   `Bootstrap policies: Qc=actor, Qt=actor`.
4. Review the config, then set `RUN_TRAINING=True` in the training cell and run it.

The notebook is saved with `RUN_TRAINING=False`, cleared outputs and no resume
call. Training builds fresh networks and empty replay. The existing executed
dual-policy notebook and run artifacts are preserved. Re-running an enabled
training cell creates another fresh run; turn the flag back off after launching.

## Checks and comparison

Focused tests cover both main-policy targets, detached gradients, unchanged
Actor objectives/noise draws, continued independent Target Actor learning,
actual gradients received by all four optimizers, matching diagnostic routing,
full/compact update equality, checkpoint roundtrips and cross-mode rejection.
CUDA tests exercise both the original and new modes.

A bounded mechanical smoke can be reproduced with:

```powershell
python scripts/validate_four_network.py --device cuda --single-policy-bootstrap `
  --output-root outputs/validation_single_policy_bootstrap_20261117
```

The smoke is not the 100k pilot. Its small replay/batch/episode budget checks
execution and all four optimizers, not performance. The new notebook is also
executed for preflight with training disabled before delivery.

Validation completed on 17 November 2026:

| Check | Result |
| --- | --- |
| Latest unique CPU test results across regression and final control tests | 51 passed, 2 CUDA-dependent skips |
| CUDA test, parametrized over the original and control modes | 2 passed |
| New control-specific final tests | 11 passed |
| CUDA HalfCheetah smoke | 48 environment steps, 32 updates per network |
| Actual new notebook execution in the GPU kernel | Passed, training disabled |
| Ruff and formatting checks | Passed |

The previously executed original notebook's distribution-state guard was
excluded from the regression command to preserve its user outputs and enabled
training flag; the new control notebook's cleared/disabled state was tested.
Both Actors and both critics changed with nonzero gradients in the CUDA smoke.
The previous run's config, metrics, summary and checkpoints retained their SHA-256
hashes. Evidence is in `outputs/validation_single_policy_bootstrap_20261117/`,
including `validation_summary.json`, XML test results, the CUDA smoke report and
the executed preflight notebook. The actual 100k pilot has not been launched.

For the actual pilot, compare 30k/40k/50k/60k returns, Q scale, gradients and
saturation against the previous dual-policy run and B. Keep the stopping guard.
Better return and calibrated values matter; a low critic loss alone is not a
success criterion. Any promising one-seed result needs independent training
seeds before general conclusions. No long training is launched during setup.
