# Three-network semi-gradient — Algorithm B

For the current four-network reward experiment, use
[four_network_lower_critic_lr.ipynb](notebooks/four_network_lower_critic_lr.ipynb).
It retains the successful main-only collection/main-policy-bootstrap algorithm,
halves both Critic learning rates to `2.5e-4`, and adds live notebook progress,
training plots and saved-model playback. Training and playback are disabled
until enabled in their cells. [Workflow](docs/FOUR_NETWORK_LOWER_CRITIC_LR.md).

The reference implementation is the stochastic-Actor semi-gradient
configuration from `combo-003_seed-1/20261113T003608927963Z_seed-1` in
`outputs/grid_searches/halfcheetah_actor-stability_full-vs-semi_500k_cuda_20261112_v1/runs`.

Critic and Target Critic use independent replay minibatches and detached
cross-bootstrap half-MSE targets. The stochastic Actor maximizes minimum Q.
All gradients are computed before the three independent Adam steps.

```text
Lc = 0.5 mean((stop_grad(r + gamma*m*Qt_next) - Qc_current)^2)
Lt = 0.5 mean((stop_grad(r + gamma*m*Qc_next) - Qt_current)^2)
La = -mean(min(Qc(s,a_pi), Qt(s,a_pi)))
```

The [algorithm reference](docs/ALGORITHM_B.md) describes gradient scope,
sampling order, diagnostics, exact settings, and saved evidence.
The historical run achieved best mean return 3762.87 and final mean 3085.53;
it reproduced the earlier B run exactly according to the saved audit.
This remains one-training-seed evidence.

## Run

1. Use the Python 3.11 environment described in [environment.yml](environment.yml)
   and install the project with `python -m pip install -e ".[dev]"`.
2. Open [main_experiment.ipynb](notebooks/main_experiment.ipynb).
3. Review [semi_gradient_reference.json](configs/semi_gradient_reference.json).
   It retains the selected run's settings with a fresh name and portable output path.
4. Run setup and validation. Training stays disabled until `RUN_TRAINING=True`.

The reference requests CUDA; set `SETTINGS["device"]="cpu"` for a CPU kernel.
New experiments create timestamped directories below `outputs/<experiment_name>`.
No long training was launched as part of this cleanup.

## Scope and verification

Historical alternative training algorithms and their dedicated entry points were
removed. Saved research outputs remain available. The prior working files were
archived in `outputs/semi_gradient_cleanup_20261116/before_cleanup.zip` with a
SHA-256 manifest before cleanup.

```powershell
python -m pytest --basetemp=outputs/pytest_semi_gradient
python -m ruff check src tests
```

Tests cover detached bootstrap gradients, independent batches, minimum-Q Actor,
optimizer ordering, sampling state, fresh-run guards, checkpoints, and short
training/evaluation flows. The cleanup also compares a short CPU trajectory
before and after changes with exact tensor equality. This does not establish a
new 500k-step result; CUDA equivalence requires an available CUDA runtime.

## Experimental four-network extension

An isolated variant adds an independently initialized, Adam-trained Target Actor.
Both Actors maximize minimum Q on current replay states; each supplies the next
action for its assigned cross-bootstrap equation. There is no Polyak update or
entropy bonus. The reference B training code is unchanged.

Use [the separate notebook](notebooks/four_network_experiment.ipynb), saved with
training disabled. [The algorithm guide](docs/FOUR_NETWORK_ALGORITHM.md) defines
the four losses, gradient scope, configuration, checkpoints and continuation.
This extension is experimental; no long-run performance improvement is claimed.
The [validation report](docs/FOUR_NETWORK_VALIDATION.md) records the CPU/CUDA
checks, bounded HalfCheetah smokes and remaining research limitations.

### Experiment 1: single-policy bootstrap control

Use [the fresh 100k pilot notebook](notebooks/four_network_single_policy_bootstrap.ipynb)
to test the main Actor in both critic backups while retaining independent
minimum-Q training for both Actors. Training is disabled by default; restart the
kernel before preflight. [The protocol](docs/FOUR_NETWORK_SINGLE_POLICY_BOOTSTRAP.md)
defines the one learning-rule change and preserves the original dual-policy mode.

### Experiment 2: mixed behavior collection

Use [the separate 100k notebook](notebooks/four_network_mixed_collection.ipynb)
to choose the main Actor or Target Actor with probability 0.5 at each step after
the 25k uniform warmup. Both critics retain main-policy bootstrap; all learning
settings match the completed 100k control. Training is disabled by default.
The [protocol](docs/FOUR_NETWORK_MIXED_COLLECTION.md) specifies source tags,
collection counters, checkpoint behavior and validation. This is a fresh run.
