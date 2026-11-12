# New Three-Network DDPG

A notebook-centered implementation of semi-gradient
actor / critic / target-critic experiments.

The Critic and Target Critic use independently sampled minibatches and fixed
cross-bootstrap values during their respective updates:

```text
D  = r + gamma * mask * Q_target(s', actor(s')) - Q_critic(s, a)
D' = r + gamma * mask * Q_critic(s', actor(s')) - Q_target(s, a)
L_critic = 0.5 * mean(D^2)       # stop-gradient through Q_target next
L_target = 0.5 * mean(D'^2)      # stop-gradient through Q_critic next
```

The conservative baseline Actor maximizes mean Q minus a weighted absolute disagreement penalty.
All three networks use distinct initialization seeds. A third, independent diagnostic minibatch
measures the whiteboard first-order decrease inequality, its Adam-step analogue,
and the actual held-out objective change before and after an update. A configurable
guard stops a run cleanly after repeated evaluations with excessive action saturation.

## Three-run conservative Actor / RMS-Q grid

Open [`notebooks/conservative_q_regularizer_grid_search.ipynb`](notebooks/conservative_q_regularizer_grid_search.ipynb).
It prepares three sequential 500k CUDA trials with identical seeds, learning
rates, Gaussian exploration, architecture, warmup, replay, and evaluation:

| Trial | Actor objective to maximize | Q regularization |
|---|---|---|
| 1 | Mean Q minus 0.5 absolute Q disagreement, exactly minimum Q | Decaying RMS-Q |
| 2 | Mean Q, no disagreement penalty | Same decaying RMS-Q |
| 3 | Same conservative Actor as trial 1 | Disabled |

All Actor objectives use `Q(s, actor(s))` on the Critic minibatch. Entropy is off.
The Q losses keep their independent semi-gradient cross-bootstrap terms:

```text
L_critic = 0.5 mean(D^2)  + beta(t) sqrt(mean(Q_critic(s,a)^2))
L_target = 0.5 mean(D'^2) + beta(t) sqrt(mean(Q_target(s,a)^2))
```

The shared `q_regularizer_coefficient` starts at `0.01`, stays fixed through
25k warmup, then decreases linearly to zero at step 500k. The fixed decay end
keeps this trajectory unchanged if a run is later extended. This copies the
**schedule** from the older 3873.13-return run; that run used a different
algorithm and does not validate applying RMS regularization to both current Qs.
The new variant is `symmetric_semi_gradient_conservative_q_rms_v1`.

Run setup, configuration, and preflight; then enable `RUN_GRID_SEARCH=True` in
the run cell. Completed trials are skipped on rerun; interrupted trials restart
fresh because `resume_incomplete=False`. Use a new search name for a changed
design. Reports identify the Actor penalty and RMS-Q schedule, and score the
last ten actual evaluations. Metrics and `q_rms_regularization.png` separate
the Bellman/RMS contributions. Planning does not start the long runs.

## Restored B and parameter grid

[`main_experiment.ipynb`](notebooks/main_experiment.ipynb) now runs the completed
**B** algorithm, with lighter reporting. The successful configuration is preserved
in [`configs/case_b_reference.json`](configs/case_b_reference.json).

```text
a = action_bias + action_scale * tanh(mu(s) + exp(log_std(s)) * epsilon)
J_actor = mean(min(Qc(s,a), Qt(s,a)))
y_c = r + gamma * mask * stop_grad(Qt(s', sampled_policy_action))
y_t = r + gamma * mask * stop_grad(Qc(s', sampled_policy_action))
```

There is no policy entropy, alpha optimizer, RMS-Q penalty, candidate-action Q
entropy, external action noise, Polyak copy, or new loss term. The two Qs retain
separate replay minibatches and independent Adam optimizers. All three directions
are calculated before any optimizer step. B's hard log-std bounds remain `[-5, 2]`.
The main control matches B's training settings; reporting/storage is lighter.

Open [`stochastic_actor_grid_search.ipynb`](notebooks/stochastic_actor_grid_search.ipynb)
for five sequential 500k CUDA candidates:

| Trial | Change from B control |
|---|---|
| 1 | None |
| 2 | Actor LR: `2.5e-6` -> `5e-6` |
| 3 | Both Q LRs: `5e-4` -> `2.5e-4` |
| 4 | Initial pre-tanh std: `0.1` -> `0.2` |
| 5 | Lower log-std bound: `-5` -> `-4` |

The values are hypotheses, not validated improvements. The default one-at-a-time
search uses 2.5M total training interactions. The four candidate values are editable; each has its own execution cell. Extra training seeds get paired
network/policy seeds across combinations. Rank by the last ten actual evaluations;
partial runs are not completed results. Completed trials are skipped; interrupted
trials restart fresh because replay is not checkpointed.

Compact reporting skips unused Q forwards and scalar metric extraction on steps
that are not reported. Finite loss/gradient checks remain on every update. Tests
compare weights, Adam state, RNG state, and short environment trajectories with
the full B path. The original 1k diagnostic timing/sampler consumption and 10k x
10 deterministic evaluation schedule are retained. Metrics are written every
500 steps, checkpoints every 25k plus best evaluations, and plots only once at
completion. This reduces processing overhead without removing optimizer updates.
Avoiding unnecessary device synchronizations follows the
[PyTorch performance guidance](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html).

Restart `new-three-network-ddpg-gpu` after source edits. Enable `RUN_TRAINING=True`
in the main notebook, or set `ENABLE_TRAINING=True` in the grid and execute only
the desired one of its five independent trial cells.
Both are disabled in the saved notebooks. Long-run results of the candidates are
untested. The original full B runner is retained in
[`stochastic_actor_no_entropy_experiment.ipynb`](notebooks/stochastic_actor_no_entropy_experiment.ipynb);
C remains available in [`policy_entropy_experiment.ipynb`](notebooks/policy_entropy_experiment.ipynb).

## Mean-residual Actor experiment

The earlier experiment used `symmetric_semi_gradient_mean_residual_actor_v1`
with entropy disabled and `actor_disagreement_penalty=0`. The Actor maximizes
the signed, unsquared mean residual:

```text
J_actor = mean((D + D') / 2)
L_actor = -J_actor
grad_actor = mean(0.5 * gamma * mask * (grad_actor Q_target_plus + grad_actor Q_critic_plus))
```

Here `Q_plus = Q(s', actor(s'))`. Replay actions, rewards, and current-state Q
values are fixed for the Actor; both next-state Q paths remain differentiable
through the action. Gamma and terminal masks are retained. The two Q networks
keep their original semi-gradient Bellman updates and separate minibatches.
All directions use the weights from before the optimizer steps.

That 500k CUDA experiment was named
`halfcheetah_mean-residual-actor_no-entropy_500k_cuda_v1`.
The current main notebook prepares the restored B algorithm described above.
Start from fresh networks and restart the kernel after source edits. Resuming
a different objective into this variant is rejected. Metrics record Actor D,
D-prime, their signed average, and both next-state Q values separately;
`actor_mean_residual_objective.png` displays this objective. The held-out
stability objective remains the sum of squared residuals used for diagnosis.

## Candidate-action Q entropy experiment

The pre-entropy implementation is preserved on
[`snapshot/halfcheetah-semi-gradient-stable-500k-v3`](https://github.com/AliEtemadfard/New_Three_Network_DDPG/tree/snapshot/halfcheetah-semi-gradient-stable-500k-v3),
commit `19a441d`. Its single-seed HalfCheetah-v5 run completed 500k steps with
final evaluation return 2508.23 and best recorded mean 2608.23. This is observed
stability for that run, not a general convergence guarantee.

The optional entropy variant preserves the deterministic actor and the detached
cross-bootstrap Bellman targets. For **each state**, sample K independent actions
uniformly within the environment's action bounds. For each Q network separately:

```text
p_j(k | s) = softmax_k(Q_j(s, a_k) / tau)
H_j(s) = -sum_k p_j(k | s) log p_j(k | s)
L_critic = 0.5 mean(D^2) - beta_critic mean(H_critic(s))
L_target = 0.5 mean(D'^2) - beta_target mean(H_target(s))
```

Entropy is in nats, bounded by `log(K)`; it is computed over candidate actions
within a state, never over unrelated transitions or over the two critics.
Positive beta encourages a flatter action-value distribution. This can also
reduce useful distinctions between actions; higher return is **not validated**.
It is a Q regularizer, not policy entropy or SAC. Actor actions and the other Q
network receive no gradient from a network's entropy term.

Set `algorithm_variant="symmetric_semi_gradient_q_action_entropy_v1"` and configure
`critic_q_entropy_coefficient`, `target_q_entropy_coefficient`,
`q_entropy_temperature`, `q_entropy_num_actions`, and `q_entropy_seed`.
Library coefficients default to zero: no candidate forward passes or extra RNG
draws occur when disabled. The earlier entropy experiment used both beta values
0.01, tau 1, and K 16. The current main notebook disables this candidate-action Q entropy;
the archived C notebook uses policy entropy. The main B notebook uses neither entropy term. More candidates add Q-network compute and memory cost.

Candidate sampling uses a dedicated CPU generator, saved in checkpoints. The
held-out stability diagnostic includes both entropy terms and reuses identical
validation candidates before and after each update. Its Bellman and entropy
components are logged separately. `q_action_entropy.png` shows raw/normalized
entropy and weighted loss contributions. These diagnostics do not establish a
return improvement. Older baseline configs/checkpoints load with entropy off;
resuming with different entropy settings is rejected to avoid mixing experiments.

## Windows setup

```powershell
git clone https://github.com/AliEtemadfard/New_Three_Network_DDPG.git
cd New_Three_Network_DDPG
conda env create -f environment.yml
conda activate new-three-network-ddpg
python -m pip install -e .
jupyter lab
```

Open `notebooks/main_experiment.ipynb` for the optimized three-network algorithm, or `notebooks/ddpg_experiment.ipynb` for the standard DDPG baseline. Select the **Python (new-three-network-ddpg)** kernel, edit the single `EXPERIMENT` cell, and run the notebook cells in order. Training starts only when you run the labeled training cell.

The standard baseline follows the [original DDPG paper](https://arxiv.org/abs/1509.02971) actor/critic and target-network equations and the [OpenAI Spinning Up PyTorch DDPG](https://spinningup.openai.com/en/latest/algorithms/ddpg.html) defaults and update schedule. Its implementation is isolated under `src/three_network_ddpg/standard_ddpg/`; environment, replay, evaluation, metrics, checkpoint, and comparison plotting infrastructure is shared.

Results are written to `outputs/<experiment-name>/<run-id>/`. Each run contains the resolved configuration, compact CSV metrics, a final summary, the generated figures, and (when enabled) one rotating `checkpoints/last.pt`. Figures are refreshed in place after every 10% of training and at completion. The notebook shows throttled progress and includes a dedicated cell for resuming an interrupted run in the same directory. Replay contents are not checkpointed, so a resumed session refills replay before optimization continues.

For mechanical verification only (not scientific training):

```powershell
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

Fresh-run protection: `train()` rejects previously used Trainers or populated replay. Rebuild with `Trainer(config).build()` for a new run. The main training cell constructs a new Trainer automatically; `build()` also resets the exploration RNG. Interrupted continuation uses a newly built Trainer and `resume()`. The restored B runner starts from fresh state; existing experiment artifacts are preserved.

The B grid now has five independent execution cells. Set `ENABLE_TRAINING=True`, run setup/preflight, then execute only the desired trial cell. Each selection shares the full manifest/leaderboard and runs no other combination. Exact formulas: [Algorithm B](docs/ALGORITHM_B.md).
