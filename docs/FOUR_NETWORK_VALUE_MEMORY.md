# Four-network deterministic actor-critic with replay value memory

The active implementation is `four_network_value_memory_ddpg_v1`: exactly two
independently initialized deterministic actors and two independently learned
scalar Q networks, four Adam optimizers, and no frozen target-model copies.
The historic names `target_actor` and `target_critic` identify learner B.

Use the [HalfCheetah notebook](../notebooks/four_network_value_memory_ddpg.ipynb)
or the [five-environment grid](../notebooks/four_network_value_memory_5env_grid.ipynb)
with a fresh kernel. Both are saved with `RUN_TRAINING=False` and empty outputs.
The HalfCheetah preset is
[`halfcheetah_value_memory_ddpg.json`](../configs/four_network/halfcheetah_value_memory_ddpg.json).

## Objectives and update order

For each learner i, keep actor mu_i, critic Q_i and replay D_i. Each transition
stores `(s,a,r,s_next,terminated,truncated,v,u)`, where v is a scalar cached
next-state own-policy value and u is its last refresh round. They are replay data,
not learned parameters. On insertion, before this step's training:

```text
v = stop_grad(Q_i(s_next,mu_i(s_next)))   # zero on true termination
u = completed_update_rounds
y = stop_grad(r + gamma*(1-terminated)*v_old)
L_Qi = 0.5 * mean((Q_i(s,a)-y)^2)
L_pi = -mean(Q_i(s,mu_i(s))) + lambda*mean(pre_tanh_logit_i(s)^2)
rho = min(rho_max, 1-exp(-(round+1-u)/T))
v_proposal = v_old + rho*(stop_grad(Q_i(s_next,mu_i(s_next)))-v_old)
```

Critic gradients flow only through the current replay-action Q; full targets are
detached. Actor gradients use current replay states and their own Q's action
derivative, with Q weights frozen. All due gradients and memory proposals are
computed before any optimizer step. Non-finite losses/gradients cancel the update.
After clipping and Adam steps, bound each actor's normalized action-change RMS on
its update batch by halving its parameter displacement (or restoring it).
Adam moments retain the proposed update. Finally commit each due critic's
precomputed memory proposal once per unique replay index. Timestamp and generation
checks reject stale or overwritten samples. True terminal references are zero;
time-limit truncations bootstrap.

Collection selects A or B with probability .5 at every step and adds Gaussian
noise in normalized action units. Each transition belongs only to its producer's
replay. Uniform-random warmup transitions are randomly assigned to one replay.
Both buffers must be ready before training. Diagnostic sampling has an isolated
RNG and never refreshes memory. No reward scaling or observation normalization
is applied. The [successful-run report](README_VALUE_MEMORY_SUCCESSFUL_RUN.md)
gives the detailed equations, exact configuration and historical measurements.

## Fixed configuration and five-environment protocol

The selected configuration uses 500k total interactions, warmup 25k, replay 1M
(500k per learner), batch 256, gamma .99, two 256-unit ReLU layers, actor/critic
LR 1e-4/3e-4, gradient clip 10, noise .2, T=200, rho_max=.25, lambda=.001 and
action-change limit .02. Actors wait 1,000 critic rounds, then update every second
round. Critics update every round. Evaluation is every 10k steps on ten fixed seeds.

The grid covers Hopper-v5, Walker2d-v5, Ant-v5, Humanoid-v5 and HumanoidStandup-v5,
with training seeds 1, 2 and 3 by default. All learning settings and the 500k budget
are fixed. Seed 1 preserves the reference RNG bundle; other seeds shift the network,
collection and replay streams. Native environment spaces set input/output dimensions
and action bounds. This is an environment/seed grid, not hyperparameter tuning.

The frozen grid JSON is copied from the completed HalfCheetah run's recorded config.
The notebook checks its content hash and permits only experiment identity,
environment, seed/RNG bundle, device and output-path differences. It executes
trials sequentially, skips matching completed trials, and stops on a partial trial
instead of silently resuming it. Use a new `GRID_NAME` for fresh retries.

Each actor is evaluated separately. `best.pt` is selected by A; `best_target_actor.pt`
by B. `last.pt` holds the final state. Final held-out evaluation uses ten separate
seeds (50001..50010) for both final policies, with no best-of-two selection.
Episode standard deviation differs from variation across training seeds. Curves
and tables preserve per-environment reward scales; do not average raw rewards across
different environments. The 500k budget may be insufficient for difficult tasks.

## Checkpoints, compatibility and research status

Explicit continuation restores all four networks/optimizers, replay references,
refresh timestamps, generation tags and RNG state; simulator state is not saved,
so continuation resets the environment. Only trusted local checkpoints should be
loaded. Historical algorithm identities are rejected. Inactive historical fields
remain in the config schema solely to read recorded value-memory configs and
checkpoints; they do not introduce entropy, stochastic policies or Polyak updates.

The completed HalfCheetah result is one-seed evidence: best A 7820.92, final A
7460.84 and final B 7180.59. Cross-environment learning performance is not yet
established. Cached references can be stale and biased, own-policy single critics
can overestimate, and the sampled-state action bound is not a return-improvement
guarantee. Neither low TD loss nor saturation alone proves success or failure.
Optional `check_deterministic_values` compares initial Q with finite-episode
discounted MC rewards and reports omitted-tail weight at truncation.

Run the focused test suite and bounded integration command in the repository
[README](../README.md). Historical experiments and local diagnostic artifacts are
not part of the publication tree. Training checkpoints and the pre-cleanup archive
remain local under ignored `outputs/`.
