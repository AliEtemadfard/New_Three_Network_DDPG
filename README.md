# Three-network semi-gradient — Algorithm B

The project now implements only the successful stochastic-Actor semi-gradient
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

Alternative training algorithms and their dedicated entry points have been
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
