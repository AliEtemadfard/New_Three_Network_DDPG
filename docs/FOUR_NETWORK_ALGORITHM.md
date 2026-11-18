# Four networks with independently trained Actors

Implementation date: 16 November 2026. This is an experimental extension of
Algorithm B, with separate training code in `src/four_network_actor_critic/`.
Passing implementation tests and short smokes does not establish better return,
stability or convergence. No long training is started by setup or validation.

## Networks and identities

| Network | Parameters | Initialization seed | Adam learning rate |
| --- | --- | --- | --- |
| Actor | theta | 1001 | 2.5e-6 |
| Critic Qc | phi | 2001 | 5e-4 |
| Target Critic Qt | psi | 3001 | 5e-4 |
| Target Actor | eta | 4001 | 2.5e-6 |

All four networks are independently initialized and directly trained. They share
no parameters or storage. Neither target network is copied from another network
or updated by Polyak averaging. Each has its own Adam, update frequency and
checkpointed optimizer state. Both Actors are state-dependent squashed Gaussian
policies, initially std=0.1 before tanh with log-std bounds [-5, 2]. Each Actor
has independent training, collection and diagnostic RNG streams (5001-5003 for
Actor and 6001-6003 for Target Actor). Evaluation does not consume those streams.

Persisted identifiers:

```text
algorithm_variant = four_network_independent_actors_min_q_v1
q_objective       = dual_policy_cross_bootstrap_semi_gradient_v1
actor_objective   = replay_state_minimum_q_v1
```

The second Actor is called Target Actor to match the research notation mu-prime;
it is a second trainable policy, not a slow target. The two policies can learn
similar behavior; separate initialization does not guarantee diversity.

## Exact objectives and gradient scope

Draw independent replay minibatches Bc and Bt from the same replay buffer.
The action `a` below is the action stored in replay. Let m=1-terminated;
time-limit truncations bootstrap. All expectations are empirical batch means.

For each policy, bounded differentiable samples use

\[
 u_i(x)=\mu_i(x)+\exp(\log\sigma_i(x))\odot\epsilon_i,
 \qquad a_i(x)=b+c\odot\tanh(u_i(x)),\quad \epsilon_i\sim N(0,I).
\]

Fresh independent policy noise is used for bootstrap actions and Actor-objective
actions. `b` and `c` are the environment's action bias and scale. Log densities
include the tanh and action-scale Jacobian, but are diagnostic only: there is no
entropy bonus, temperature optimizer, external action noise or Q regularizer.

The image's cross-bootstrap wiring is retained:

\[
 D=r+\gamma mQ_t(s',a_\theta(s'))-Q_c(s,a),
 \qquad D'=r+\gamma mQ_c(s',a_\eta(s'))-Q_t(s,a).
\]

Actual critic training uses **semi-gradients**, with the complete targets detached:

\[
 y_c=\operatorname{sg}[r+\gamma mQ_t(s',a_\theta(s'))],\qquad
 L_c=\tfrac12 E_{B_c}[(Q_c(s,a)-y_c)^2],
\]

\[
 y_t=\operatorname{sg}[r+\gamma mQ_c(s',a_\eta(s'))],\qquad
 L_t=\tfrac12 E_{B_t}[(Q_t(s,a)-y_t)^2].
\]

Thus Lc differentiates only Qc at the replay action, and Lt only Qt at the replay
action. Neither loss differentiates through the bootstrap Q or either Actor.
No shared full-residual objective trains the critics in this variant.

Both Actors maximize minimum Q on **current replay states s**. This keeps the
state choice of current B; the next-state objectives written in green in the
image are not used. Only the old Actor objective is replaced, as agreed:

\[
 J_\theta=E_{s\in B_c,\epsilon}
 [\min(Q_c(s,a_\theta(s)),Q_t(s,a_\theta(s)))],\quad L_\theta=-J_\theta,
\]

\[
 J_\eta=E_{s\in B_t,\zeta}
 [\min(Q_c(s,a_\eta(s)),Q_t(s,a_\eta(s)))],\quad L_\eta=-J_\eta.
\]

Both Qs in each expression receive the **same action from that expression's
Actor**. This is not a minimum over the two Actors' actions. Q weights are frozen
for these forwards, while Q derivatives with respect to action remain live.
Each Actor loss differentiates only its own Actor, including its mean and
log-std heads. It is not an optimization of D, D-prime or squared residuals.

The code preserves B's arithmetic `0.5*(Qc+Qt)-0.5*abs(Qc-Qt)` for minimum Q,
including equal weights for the two Q derivatives at an exact tie. Away from
ties, only the lower Q supplies the action gradient in a sample.

## Update and environment schedule

1. After uniform warmup, only the main Actor samples behavior actions. The Target
   Actor never selects training-environment actions in this version.
2. Store (s,a,r,s',terminated,truncated) in shared replay. Select the following
   behavior action before the current optimizer updates, preserving B's timing.
3. Updates become eligible after `warmup_steps` when replay has at least one full
   batch. Sample Bc, then Bt; each Actor uses its corresponding critic's batch.
4. Form both detached targets and both Actor objectives from pre-update weights.
5. Calculate all due gradients before **any** optimizer step. Check all losses
   and due gradients for finite values; on failure no optimizer is stepped.
6. Apply Adam in order Qc, Qt, Actor, Target Actor, for the networks due to update.
   Frequencies are measured against the eligible-update counter; all default to 1.

The default budget is 500,000 environment steps, warmup 25,000, batch size 256,
gamma 0.99 and replay capacity 1,000,000. With default schedules and no early
stop, there are 475,000 updates per network. Architecture is [256,256] with ReLU.
The saved config contains all effective settings, including separate Target
Actor std settings, learning rate, sampling seed and update frequency.

## Evaluation, diagnostics and artifacts

Both policies are evaluated separately using deterministic `b+c*tanh(mean)`
actions on the same fixed evaluation seeds. Evaluation runs at step 0, at the
configured frequency and at normal completion. `best.pt` selects the **main
Actor** evaluation mean. A poor Target Actor result cannot replace this criterion.
The main Actor's existing saturation guard is retained: action magnitude >0.95
in normalized units, fraction threshold 0.9 for three evaluations from step
40,000. Target Actor saturation is logged independently but does not silently
change the main stopping rule.

Artifacts live under `outputs/four_network/<experiment_name>/<timestamp_seed>/`:

- `config.json`, `metrics.csv`, and `summary.json`;
- seven figures: both-policy returns, critic losses, Actor losses, policy std,
  saturation, all four gradient norms, and replay-action Q means;
- `checkpoints/last.pt`, optional `best.pt` and optional periodic checkpoints.

The optional held-out residual diagnostic reports 0.5*mean(D^2+D-prime^2)
before and after an update, using the same batch and the same two diagnostic
policy-noise samples. Its dedicated RNGs do not alter training/collection RNGs.
This scalar is a diagnostic, not a training loss or convergence certificate.
The old three-network first-order inequality is not reported for four networks.

`collect_metrics=False` uses the same loss and optimizer code path while omitting
scalar reporting. This avoids a second implementation of the learning rule.

## Run and continue

Open `notebooks/four_network_experiment.ipynb`, select the intended Python
kernel, and run setup/configuration/preflight. Review the printed Python path,
PyTorch build and resolved device. Training is saved with `RUN_TRAINING=False`.
Change the experiment name and set that flag to True when ready to launch.
The config file is `configs/four_network/halfcheetah_independent_actors.json`.
`device="auto"` selects CUDA only if the selected kernel supports it; set
`device="cuda"` to require CUDA and fail clearly if it is unavailable.

The package is discovered by the existing setuptools `src` layout. Reinstall
editable metadata after adding the package if importing outside this notebook:

```powershell
python -m pip install -e . --no-deps
```

Alternatively, add this repository's `src` directory to `PYTHONPATH`. The notebook
does this explicitly after locating the repository root.

Fresh training requires a newly built Trainer with empty replay and no Adam
history. Calling train again on a used Trainer is rejected. No historical run
is resumed automatically, and B checkpoints/configurations are incompatible.

For explicit continuation of a trusted local `last.pt`:

```python
from dataclasses import replace
from four_network_actor_critic import Trainer
from four_network_actor_critic.trainer import load_run_config

config = load_run_config(run_directory, device="cpu")  # choose the intended device
config = replace(config, total_environment_steps=600_000)
result = Trainer(config).build().resume(run_directory)
```

Checkpoints save all four networks, all four Adam states, six policy RNGs,
occupied replay arrays, replay-sampling RNG, collection RNG and global RNGs.
The simulator state is **not** saved: continuation resets the environment into
a new episode and is not bitwise equivalent to uninterrupted training. The
summary reports this explicitly. In-place continuation from best/older periodic
checkpoints is rejected to avoid appending an earlier model to a later timeline.
Changes to learning rules/settings are rejected on resume; use a fresh run.

## Validation

```powershell
$env:PYTHONPATH = (Join-Path $PWD 'src')
python -m pytest tests/four_network -q --basetemp=outputs/pytest_four_network
python -m ruff check src/four_network_actor_critic tests/four_network
```

Tests compare loss values and actual gradients handed to all four Adam
optimizers against explicit pre-update calculations. They verify bootstrap
Actor routing, terminal/truncation masks, current-state Actor inputs, no cross
network gradients, action-gradient flow to both Actor heads, update order,
individually selectable optimizers, full/compact equivalence, evaluation RNG
isolation, checkpoint next-update equivalence, replay persistence, continuation
guards and fresh-run guards. CPU and any available CUDA smoke results are
recorded separately in the validation report.

## Research interpretation

The two policies can differ, so the two cross-bootstrap equations need not
represent the same single-policy value function. Taking their minimum is the
chosen Actor objective, not a proven lower bound on the behavior policy's
return. Directly training a second Actor does not create a slow bootstrap
reference. Assess this experiment against B with fresh paired training seeds,
return curves and Q/gradient/saturation diagnostics before drawing conclusions.
