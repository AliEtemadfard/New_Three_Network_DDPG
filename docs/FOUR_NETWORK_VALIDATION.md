# Four-network implementation validation

Date: 16 November 2026. Local branch: `feature/four-network-independent-actors`.
The mathematical specification is [FOUR_NETWORK_ALGORITHM.md](FOUR_NETWORK_ALGORITHM.md).

## Result

The agreed implementation is available in `src/four_network_actor_critic/`:
two independently initialized and Adam-trained critics, two independently
initialized and Adam-trained squashed Gaussian Actors, detached cross-bootstrap
targets, and minimum-Q objectives on current replay states for both Actors.
There are no Polyak updates or entropy bonuses. Only the main Actor collects data.
The reference B source, reference JSON and original notebook are unchanged.

## Checks performed

| Check | Result |
| --- | --- |
| Complete CPU regression suite, including B and the new variant | 90 passed, 3 CUDA-dependent skips |
| Final targeted trainer/config/notebook tests after adding interruption coverage | 23 passed |
| Latest unique CPU cases across those runs | 91 passed, 3 skipped, 0 failed |
| Four-network CUDA gradient/update/checkpoint test | 1 passed |
| Ruff over all source/tests and the smoke script | Passed |
| Formatting of the new package/tests/script | Passed |
| Git whitespace check | Passed |
| Actual notebook execution, with training disabled | Passed using the CUDA interpreter |

The unique-case count deduplicates repeated test names, taking the final result.
The CPU run used `new-three-network-ddpg` with PyTorch `2.7.1+cpu`.
The CUDA checks used `new-three-network-ddpg-gpu`, PyTorch `2.7.1+cu118`, and an
NVIDIA GeForce RTX 3060 Laptop GPU. The skipped CPU cases are CUDA-specific;
the new four-network CUDA test was explicitly run in the GPU environment.

Tests verify the explicit scalar losses, assigned Actor in each bootstrap,
termination and truncation masks, current-state Actor inputs, and loss gradients
only to the owning network. They also check mean/log-std Actor gradients,
the exact gradients received by each optimizer, all four gradients computed
before the first optimizer step, independent update flags and clipping,
no shared network storage, and rejection of incompatible checkpoint identities.

Full and compact reporting modes produced bitwise equal network, Adam and policy
RNG states on both CPU and CUDA. Saving/restoring an algorithm checkpoint also
reproduced the next update exactly, including CUDA loading through CPU storage.
Evaluation of either policy left all training state unchanged.

Trainer checks cover all four update counters, Target Actor scheduling, replay
ring contents and sampler state, checkpoint continuation, fresh-run protection,
interrupted runs, prevention of appending an older best checkpoint, and main-Actor
only collection. The separate notebook was executed through an actual Jupyter
kernel with the default 500k configuration **without starting training**.

## Bounded HalfCheetah smokes

Both CPU and CUDA completed 48 environment steps and **32 Adam updates per
network**, using the reference [256,256] architecture. For a bounded mechanical
check, batch size was 16, warmup 16, replay capacity 1024, episode limit 12,
and evaluation used one fixed seed. Both policies were evaluated independently.

All four networks changed, all four logged gradient norms were nonzero, all
parameters remained finite, and all Adam per-parameter counters reached 32.
Both runs produced metrics, seven figures, last/best checkpoints and summaries.
The CUDA return and gradient plots were visually inspected and were readable.
Source SHA-256 values in both smoke reports match the final production source.

Reproduce these bounded smokes with the intended interpreter:

```powershell
python scripts/validate_four_network.py --device cpu
python scripts/validate_four_network.py --device cuda
```

The script restricts the budget to 32-512 environment steps. It does not launch
a long experiment. For real training, use the separate notebook instead.

## Saved evidence

All evidence is under `outputs/four_network_validation_20261116/`:

- `validation_summary.json`: test counts, notebook result and evidence locations;
- `cpu_tests.xml`, `training_final_tests.xml`, `cuda_tests.xml`: test cases/results;
- `cpu_smoke.json`, `cuda_smoke.json`: interpreter/device, run paths, gradient
  checks and source hashes;
- `notebook_preflight.executed.ipynb`: the executed CUDA preflight with training disabled;
- timestamped CPU/CUDA smoke run directories with actual artifacts.

## Limits and handoff

These checks establish the tested implementation behavior. They do not establish
long-run performance, convergence or superiority to B. No 500k-step training
was started. Dependency deprecation warnings were present; there were no failing
tests in the final validation runs.

Checkpoints preserve replay, weights, optimizers and RNG states. The simulator
state is not saved, so explicit continuation starts a new episode and is not an
uninterrupted-trajectory reproduction. This is also recorded in run summaries.

To start research training, open `notebooks/four_network_experiment.ipynb`, select
the GPU environment if desired, run setup/preflight, choose a fresh experiment
name, and set `RUN_TRAINING=True` only when ready. The notebook on disk retains
`RUN_TRAINING=False` with cleared outputs. No commit or push was performed.
