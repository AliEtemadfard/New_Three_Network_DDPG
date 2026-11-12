# Current Q objective and ablation

`q_objective="shared_full_residual_v1"` identifies the current Q rule. Existing
control/deterministic variant names containing `semi_gradient` are retained for API
continuity; Q loss identity is checked separately. Legacy checkpoints without that
identity are incompatible.

## Base objectives

```text
epsilon ~ Normal(0,I)
u = mu_theta(s) + exp(clip(log_std_theta(s), -5, 2)) * epsilon
a = action_bias + action_scale * tanh(u)
J_actor = mean(min(Qc(s,a), Qt(s,a)))
L_actor = -J_actor

D  = r + gamma*m*Qt(s',a') - Qc(s,a)
D' = r + gamma*m*Qc(s',a') - Qt(s,a)
L  = 0.5 * mean(D^2 + D'^2)
grad_c L = mean(-D*grad_c Qc(s,a) + gamma*m*D'*grad_c Qc(s',a'))
grad_t L = mean(-D'*grad_t Qt(s,a) + gamma*m*D*grad_t Qt(s',a'))
```

Initial pre-tanh std is 0.1. Q weights are fixed for the Actor gradient; gradients
through actions reach both policy heads. Measured policy entropy is diagnostic
only. No entropy bonus enters the Actor loss or Bellman targets.

Each selected Q's current and next outputs stay live; both outputs of the other Q
and the sampled next action are detached. Critic and Target Critic use independent
minibatches. Within each minibatch both residuals use the same next action.
Actor states come from the Critic minibatch. Compute all directions before any
Adam step. True termination masks bootstrap; truncation bootstraps.
Target Critic is independently optimized, with no Polyak copy.

## Three modes

1. **Baseline:** the base objectives above.
2. **Q entropy:** per state, sample 16 bounded uniform actions. For each Q
   separately, compute `p=softmax(Q(s,a_k)/tau)`, tau=1, and add
   `-0.01*mean(-sum_k(p*log(p)))` to its loss. The entropy axis is candidate
   actions within one state, in nats, at most log(16). Candidates are detached
   and use a dedicated checkpointed RNG.
3. **Q RMS:** add `beta(t)*RMS(Qc(s,a_replay))` to the Critic loss and
   `beta(t)*RMS(Qt(s,a_replay))` to the Target Critic loss.
   `RMS(q)=norm(q,2)/sqrt(batch_size)` has a finite zero subgradient at all-zero Q.
   This penalizes Q outputs; it is not parameter weight decay.

RMS beta is 0.01 through 25k warmup, then
`beta(t)=0.01*max(0,1-(t-25000)/(500000-25000))`. The explicit end stays 500k
if the run is extended. Q entropy is constant; RMS is off in that mode.
Neither term enters the Actor loss. Held-out stability diagnostics include active
Q penalties and reuse identical policy noise/candidates before and after updates.
Compact steps preserve all Q gradient paths, penalties, RNG consumption and finite
checks while skipping scalar reporting. Full/compact equality is tested on CPU
and CUDA when available.

## Previous entropy evidence

The selected implementation is **candidate-action Q entropy**. Local source artifacts:

```text
outputs/halfcheetah_q-action-entropy_beta0p01_tau1_k16_500k_cuda_v1/
    20261108T151401656236Z_seed-1/config.json
    20261108T151401656236Z_seed-1/summary.json
    20261108T151401656236Z_seed-1/metrics.csv
```

Verified during this change: status interrupted, 374,890 steps, final evaluation
mean 1799.9569556649062, best scheduled mean 1892.9079003332124.
Settings: both entropy coefficients 0.01, tau 1, K 16, Actor LR 2.5e-6, both Q
LRs 5e-4, deterministic Actor and external Gaussian noise 0.1.
This run predates the full-residual Q loss.

The stored automatic policy-entropy C runs were interrupted and ended with negative
final means (-170.23 and -66.61). They do not support choosing that implementation
as the previously working entropy. The new grid reuses the Q-entropy formula and
coefficients while preserving the current stochastic Actor and Q loss. Its reward
performance remains untested. The RMS coefficient/schedule is also experimental;
the previous RMS grid does not validate it on this loss.

## Learning rates and fairness

Shared Q rates: 2.5e-5, 5e-5, 1e-4, 2e-4, 3e-4, 5e-4.
Actor LR stays 2.5e-6 so each mode has one LR axis and exactly six trials.
Smaller rates probe the additional next-state Q gradient paths, retaining the
former 5e-4 endpoint. No optimum is asserted.

Trials use 500k steps, 25k warmup, batch 256, two 256-unit ReLU layers, gamma 0.99,
frequency-one updates, ten deterministic evaluation episodes every 10k steps,
and identical saturation protection. Seed 1 retains reference streams.
Other seeds receive offset `10000*(seed+1)` on network, policy and candidate-action
seeds, paired across combinations. Training/replay seeds use the selected seed.

## Cleanup

Kept: current single-run notebook, new ablation notebook, separate standard DDPG
comparison, shared runtime/plotting infrastructure and active numerical tests.
The deterministic conservative/Q-entropy/RMS library modes remain for formula checks.

Removed: ten superseded beta/adaptive/distance/old-grid/entropy notebooks, the
outdated case-B config and semi-gradient formula document, old training strategy,
policy-entropy/alpha tuning, mean-residual Actor branch, unused semi-gradient loss
helper, no-op beta/agreement/consistency fields, legacy paired-coefficient grid
builder and tests exclusively for retired behavior. Mathematical tests for active
gradients, schedules, replay, checkpoints and standard DDPG remain.

Real research outputs/checkpoints are retained. Temporary test/smoke artifacts and
caches are reproducible and may be cleared. Deleted tracked files are recoverable
from Git history. No commit, push, merge or long training is part of this change.
