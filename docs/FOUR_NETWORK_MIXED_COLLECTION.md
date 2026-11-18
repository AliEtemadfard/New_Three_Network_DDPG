# Experiment 2: per-step mixed behavior collection

This experiment changes only the behavior distribution relative to the completed
100k single-policy-bootstrap control. It tests whether collecting actions from
both Actors helps the second Actor learn from a broader replay distribution.
It is an experimental hypothesis, not a validated performance improvement.

## Protocol

Open `notebooks/four_network_mixed_collection.ipynb`, restart the kernel and
select the CUDA-enabled `new-three-network-ddpg-gpu` environment. Run preflight,
then set `RUN_TRAINING = True` in the training cell. Delivery keeps it False.
The notebook starts fresh networks and replay, with a new experiment name;
it does not resume the previous run.

Preset: `configs/four_network/halfcheetah_mixed_collection.json`. Its learning
settings come from the saved config of control run
`20261117T155807651734Z_seed-1`, which completed 100k interactions. The current
editable experiment-1 preset has a 500k budget; it is left unchanged.

HalfCheetah-v5, training seed 1, 100,000 total interactions, 25,000 uniform warmup,
batch size 256, replay capacity 1M, gamma 0.99, hidden layers 256/256. Initialization
seeds remain 1001/2001/3001/4001. Both critic rates remain 5e-4; both Actor rates
remain 2.5e-6, all update frequencies 1. Absent early stopping, each network gets
75,000 Adam updates. Ten fixed deterministic evaluation episodes per policy
every 10k steps; the main-policy saturation guard is unchanged. Best checkpoint
selection remains based on the main Actor.

## Collection and algorithm

During warmup use the same uniform bounded-action sampler as the control.
After warmup, draw an independent selector **at every environment step**:

\[
z_t\sim\operatorname{Bernoulli}(0.5),\qquad
a_t\sim\begin{cases}
\pi_\theta(\cdot\mid s_t),&z_t=0,\\
\pi_\eta(\cdot\mid s_t),&z_t=1.
\end{cases}
\]

This is a mixture of squashed-Gaussian policies, not an average of their actions,
and not an episode-level policy assignment. The realized count is approximately
50/50; equality is not enforced. There is one `env.step` and one shared-replay
insertion per interaction. Both policies retain their own collection-noise RNG;
the independent selector uses seed 7001. Warmup consumes no selector draws.

Sample independent replay minibatches Bc and Bt. The original single-policy
cross-backup equations remain:

\[
y_c=\operatorname{sg}\left[r_c+\gamma m_c
 Q_t(s'_c,a'_\theta)\right],\quad
a'_\theta\sim\pi_\theta(\cdot\mid s'_c),
\]
\[
y_t=\operatorname{sg}\left[r_t+\gamma m_t
 Q_c(s'_t,\widetilde a'_\theta)\right],\quad
\widetilde a'_\theta\sim\pi_\theta(\cdot\mid s'_t).
\]

Here sg detaches the entire target and m=1-terminated, including bootstrap on
time-limit truncation. Next-action draws remain independent on the two sides.
The target-side noise stream is retained from experiment 1.

\[
L_c=\tfrac12\mathbb E_{B_c}(Q_c(s,a)-y_c)^2,\qquad
L_t=\tfrac12\mathbb E_{B_t}(Q_t(s,a)-y_t)^2,
\]
\[
L_\theta=-\mathbb E_{s\sim B_c,\,a\sim\pi_\theta}
 \min\{Q_c(s,a),Q_t(s,a)\},\qquad
L_\eta=-\mathbb E_{s\sim B_t,\,a\sim\pi_\eta}
 \min\{Q_c(s,a),Q_t(s,a)\}.
\]

Compute all four gradients before stepping any optimizer. Actor gradients flow
through the action input of frozen critics. Then step the four independent Adam
optimizers in the established order Qc, Qt, main Actor, Target Actor. The behavior
action for the next step is still sampled before the current update, preserving
the control's timing. No changes to entropy, std bounds, losses, masks, penalties,
learning rates, target wiring, replay sampling, or update schedules are made.

The Qs still evaluate a first action followed by the main policy. Even with mixed
replay, Q(s, a_target) does not become the autonomous Target Actor return.

## Audit and continuation

`metrics.csv` and `summary.json` record cumulative executed-transition counts:

- `collection_warmup_steps`
- `collection_actor_steps`
- `collection_target_actor_steps`
- `collection_target_actor_fraction`: target count divided by both policy counts,
  excluding warmup; zero when no policy action has executed yet.

The three counts sum to the environment step. A prefetched but unexecuted action
does not count. Checkpoints include `collection_rng` and
`pending_collection_source`, so the next selected policy is not skipped on resume.
Each policy's collection-noise RNG remains in the algorithm checkpoint.

Replay `collection_sources` is int8 and follows the physical ring storage, with
codes `-1=unknown legacy`, `0=uniform warmup`, `1=actor`, `2=target_actor`.
It is audit metadata and is not used in minibatch sampling or loss computation.
Legacy replay snapshots load with unknown tags. Resume rejects changes to the
collection mode or selector seed before loading networks. Existing main-only
checkpoints remain readable using the default collection mode.

Environment simulator state is not checkpointed. Resume resets the environment
and resamples the pending action for that new state using restored weights/RNG;
it is not an uninterrupted-trajectory reproduction. The selected policy identity
is preserved. Fresh training is the intended comparison.

## Validation and interpretation

Implementation tests cover actual behavior actions, expected selector sequence,
source tags after ring wraparound, counts, saved selector/pending source, resume
compatibility, four gradient formulas, main-policy-only backups and full/compact
equivalence. A bounded HalfCheetah CUDA smoke and disabled notebook preflight
are recorded under `outputs/validation_mixed_collection_20261118/`.

Compare main and Target Actor returns at the same 30k--100k checkpoints against
the saved experiment-1 control, together with Q scale, gradients, std and saturation.
Check actual source counts first. A better Target Actor with stable main returns
would support the coverage hypothesis for this seed. Worse main returns are
also possible when collecting from a weak policy. One training seed and short
mechanical tests do not establish general performance or convergence.
