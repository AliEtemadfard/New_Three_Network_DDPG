# Algorithm B: independent cross-bootstrap semi-gradient

This is the sole active training algorithm. Its reference run is:

```text
outputs/grid_searches/halfcheetah_actor-stability_full-vs-semi_500k_cuda_20261112_v1/
  runs/combo-003_seed-1/20261113T003608927963Z_seed-1
```

The identifiers are `symmetric_semi_gradient_stochastic_actor_v1` and
`independent_cross_bootstrap_semi_gradient_v1`. The portable configuration is
[`semi_gradient_reference.json`](../configs/semi_gradient_reference.json).

## Losses and gradient scope

Let `Qc` be Critic and `Qt` be Target Critic. Draw independent minibatches `Bc`
and `Bt` from the same replay buffer. For each batch, independently sample the
next action from the current squashed Gaussian policy. Let `m = 1 - terminated`;
time-limit truncations still bootstrap.

```text
yc = stop_grad(r + gamma*m*Qt(s_next, a_next))       on Bc
yt = stop_grad(r + gamma*m*Qc(s_next, a_next))       on Bt

Lc = 0.5 * mean((yc - Qc(s,a))^2)                  on Bc
Lt = 0.5 * mean((yt - Qt(s,a))^2)                  on Bt

a_pi = bias + scale*tanh(mu(s) + exp(log_std(s))*epsilon)
J_actor = mean(min(Qc(s,a_pi), Qt(s,a_pi)))         on Bc
L_actor = -J_actor
```

Only current-state `Qc` receives gradients from `Lc`; only current-state `Qt`
receives gradients from `Lt`. Both bootstrap targets are detached, including
their policy actions. Actor gradients pass through Q with respect to sampled
actions; the Actor update leaves both critics unchanged.

To preserve the tested numerical arithmetic, the code evaluates Actor drive as
`0.5*mean(Qc+Qt) - 0.5*mean(abs(Qc-Qt))`. This equals minimum Q mathematically.
There is no entropy bonus or Q regularization.

All three gradient sets are computed from pre-update network weights before
any optimizer steps. Adam steps then run in Critic, Target Critic, Actor order.
Target Critic has its own independent initialization and Adam optimizer;
it is not a copied, frozen, or Polyak-updated network. There is no target Actor.

## Reference settings and timing

| Setting | Reference |
| --- | --- |
| Environment / training seed | HalfCheetah-v5 / 1 |
| Environment steps / random warmup | 500,000 / 25,000 |
| Replay capacity / batch size | 1,000,000 / 256 |
| Gamma | 0.99 |
| Hidden layers / activation | 256, 256 / ReLU |
| Actor / Critic / Target Critic initialization seeds | 1001 / 2001 / 3001 |
| Actor learning rate | 2.5e-6 |
| Both Critic learning rates | 5e-4 |
| Update frequency | All three every eligible environment step |
| Adam | betas=(0.9, 0.999), eps=1e-8; no weight decay or clipping |
| Policy initial std / log-std limits | 0.1 / [-5, 2] |
| Policy sampling seed | 5001 |
| Evaluation | Every 10,000 steps; 10 deterministic episodes |
| Evaluation seeds | 101, 202, 303, 404, 505, 606, 707, 808, 909, 1010 |
| Metrics / stability diagnostic | Every 500 / 1,000 steps |
| Checkpoints | Best and last; last refreshed every 25,000 steps |
| Saturation stop | Fraction >=0.9 for 3 evaluations, from step 40,000 |

Collection uses uniform random actions during warmup, then stochastic policy
actions without external Gaussian noise. Deterministic evaluation uses
`tanh(mu)` and consumes no training or collection noise. The behavior action for
the following transition is selected before the current optimizer update,
preserving reference timing. Training, collection, and diagnostic policy noise
use separate saved RNG streams. Replay sampling order is Critic, Target Critic,
then diagnostic batch when due; changing that order changes the trajectory.

The held-out stability diagnostic is retained because it was enabled in the
reference run. It measures the scalar residual sum `0.5*mean(D^2 + D_prime^2)`
and compares its local change to the actual semi-gradient update directions.
That scalar is a diagnostic, not either critic's training loss or a convergence
guarantee. Both residual components remain available in plots; only D on Bc and
D-prime on Bt train the corresponding critic.

## Saved evidence

The selected run completed 500,000 environment steps and 475,000 updates per
network. Its best scheduled evaluation mean was **3762.8692** at step 480,000;
the final evaluation mean was **3085.5337**. These are one-training-seed results.

The saved audit in `outputs/review_actor_stability_20261113/audit.json` reports
zero difference from the previous B run across 50 evaluations, 950 rows of each
compared training metric, and 673,866 final algorithm-state tensor elements.
This is a reproduction of the earlier result, not independent new evidence.
Original configs, metrics, and checkpoints remain in their output directories.

## Fresh work and historical loading

Use [`main_experiment.ipynb`](../notebooks/main_experiment.ipynb), which saves
`RUN_TRAINING=False`. Choose a new experiment name for subsequent changes.
Setup and validation do not train or automatically resume a historical run.
The reference JSON requests CUDA explicitly; select CPU explicitly if needed.
`ExperimentConfig()` uses the same training settings and automatic device choice.

Historical B configs can still load their inactive zero entropy/regularizer
fields; non-reference values and other algorithm identifiers are rejected.
Their unused entropy RNG checkpoint entry is ignored. The active implementation
contains no entropy or regularizer training path. Resume is explicit and
validates algorithm settings. Replay contents were not saved by the historical
trainer, so resume cannot reproduce an uninterrupted training trajectory.

Other algorithm code, configurations, notebooks, and dedicated tests were
removed from the active tree. The pre-cleanup working files, including local
uncommitted edits, are archived with a SHA-256 manifest in
`outputs/semi_gradient_cleanup_20261116/before_cleanup.zip`.
