# Four-network actor-critic with replay value memory

This branch contains one active algorithm: `four_network_value_memory_ddpg_v1`.
It trains two independent deterministic actors and two own-policy scalar critics,
with two policy-separated replay buffers. Each transition stores a slowly refreshed
scalar bootstrap reference. All four Adam gradients use the same pre-update weights.

## Run

Use Python 3.11 and install the project:

```powershell
python -m pip install -e ".[dev]"
```

The dependencies, including Gymnasium/MuJoCo, are pinned in
[pyproject.toml](pyproject.toml); [environment.yml](environment.yml) is also provided.
For GPU runs, use a PyTorch installation compatible with the available CUDA runtime.
Notebooks print their interpreter, Torch version and resolved device.

- [HalfCheetah notebook](notebooks/four_network_value_memory_ddpg.ipynb): a fresh
  run using the successful configuration, with optional own-policy Q/Monte Carlo checks.
- [Five-environment grid](notebooks/four_network_value_memory_5env_grid.ipynb):
  Hopper-v5, Walker2d-v5, Ant-v5, Humanoid-v5 and HumanoidStandup-v5. The default is
  five environments x three independent training seeds, 500k transitions per trial.
  Learning hyperparameters stay fixed; environment dimensions and action bounds
  come from Gymnasium. Each environment has an independently executable cell.

Start a fresh kernel, run setup/preflight, and enable `RUN_TRAINING=True` when ready.
Both notebooks are published without executed outputs and with training disabled.
The grid creates fresh trials, skips matching completed trials, and never resumes
partial trials implicitly. It reports A and B separately, with a separate final
held-out evaluation, learning curves and CSV summaries. A full default grid uses
7.5 million training transitions plus evaluations; replay/checkpoints can use
tens of GB of disk space. `DEVICE="auto"` selects CUDA when available, otherwise CPU.

## Algorithm and settings

For learner i, the detached critic target uses the **old stored** next-state value:

```text
y_i = stop_grad(r + gamma * (1-terminated) * v_i)
L_Qi = 0.5 * mean((Q_i(s,a) - y_i)^2)
L_pi = -mean(Q_i(s,mu_i(s))) + 0.001 * mean(logit_i(s)^2)
rho = min(0.25, 1-exp(-reference_age/200))
v_proposal = v_old + rho * (stop_grad(Q_i(s_next,mu_i(s_next))) - v_old)
```

The memory proposal uses pre-update networks and is committed after successful
optimizer updates. Time-limit truncations bootstrap; true terminations do not.
Actor action-change RMS is limited to .02 on its update batch. No extra target
network, Polyak averaging, entropy term, cross-bootstrap or twin-Q minimum is used.

Actor/critic learning rates are `1e-4 / 3e-4`; hidden layers `256,256`, batch `256`,
gamma `.99`, warmup `25k`, total replay `1M`, collection noise `.2`, gradient clip
`10`. Critics update each round; actors start after 1,000 rounds and update every
second round. [Detailed workflow and equations](docs/FOUR_NETWORK_VALUE_MEMORY.md).
The [frozen grid reference](configs/four_network/value_memory_5env_reference.json)
is copied from the completed run's recorded config, not inferred from defaults.

## Recorded result and limits

The completed 20 November 2026 HalfCheetah-v5 run used one training seed and 500k
transitions. Actor A reached best selection mean **7820.92** at 490k and final
mean **7460.84**. Actor B reached best/final mean **7180.59** at 500k.
[Exact run identity, formulas and results (Persian)](docs/README_VALUE_MEMORY_SUCCESSFUL_RUN.md).
These are repeated checkpoint-selection evaluations, not held-out final scores.
The five-environment grid has only bounded integration validation so far;
full-run learning performance and successful transfer remain untested. No novelty,
general superiority or convergence claim is made.

## Verification

```powershell
python -m pytest --basetemp=outputs/pytest_value_memory
python -m ruff check src tests scripts notebooks
python -m ruff format --check src tests scripts notebooks
python scripts/validate_value_memory.py --device cpu
# When CUDA is available:
python scripts/validate_value_memory.py --device cuda
```

The validation script runs a bounded 128-step HalfCheetah smoke, not a performance
benchmark. Tests cover gradient ownership/order, replay-memory timing and
persistence, masks, non-finite rejection, scheduling, bounded actor steps,
continuation, MC discounting and a known Bellman-value problem.

Only this algorithm, its required utilities, tests, two notebooks and documentation
are published. `src/three_network_ddpg` retains its import-compatible name but now
contains shared environment/network/replay/persistence/evaluation utilities only.
Historical algorithm entry points and unrelated experiments were removed from this
branch's current tree. Checkpoints, training artifacts and the local cleanup archive
stay under ignored `outputs/`; they are not included in Git.
