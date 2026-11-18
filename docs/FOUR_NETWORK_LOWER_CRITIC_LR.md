# Reward-focused experiment: lower Critic learning rate

Open `notebooks/four_network_lower_critic_lr.ipynb`. This is the current entry
point for the new experiment, live training display, and saved-model playback.
Previous executed notebooks, presets and run artifacts are preserved.

## Learning rule

The preset `configs/four_network/halfcheetah_lower_critic_lr.json` starts from
the successful 500k main-only run `20261117T184824227326Z_seed-1`. It changes
only the two Critic learning rates, from 5e-4 to 2.5e-4, and the experiment name
and portable output path. The Actor rates remain 2.5e-6.

Only the main Actor collects data after the same 25k uniform warmup. Both
Critics bootstrap with main-policy actions; both independent Actors maximize
minimum Q on their current replay-state minibatches. Both critic targets are
detached. Four independent networks/Adam optimizers and the established update
order are retained. There is no new entropy term, mixture collection, target
averaging, policy delay or added exploration noise. The loss implementation
`algorithm.py` is unchanged.

The total budget remains 500k interactions and, absent early stopping, 475k
updates per network. Initialization, sampling seeds, replay, architecture, masks,
metrics, evaluation schedule and saturation stopping rule match the control.
This change is a research hypothesis, not a verified reward improvement.

## Training in Jupyter

1. Restart the kernel and select `new-three-network-ddpg-gpu`.
2. Execute setup/configuration and preflight. Preflight builds fresh networks
   without training, loading a checkpoint or creating a run directory.
3. Set `RUN_TRAINING = True` in the training cell and run it. Each enabled
   execution starts a fresh timestamped run; it never resumes an old model.

The progress display updates at the configured 1k-step progress interval and
evaluation points. It shows percentage, updates, elapsed time, ETA, throughput,
losses, latest main evaluation and best return. One dashboard shows evaluation
returns, critic losses, Actor losses, Q means, standard deviations and saturation.
It refreshes every `PLOT_EVERY_STEPS` (default 50k) and on completion/interruption.
Displays update in place. The normal metrics/checkpoints/final figures are saved.

Plot frequency is a notebook display setting, not a learning hyperparameter.
The observer reads persisted metrics and receives copies of progress state. It
does not evaluate extra episodes or draw extra replay/policy samples. A display
failure disables the display and prints its reason while training continues.

## Run and watch a saved model

The viewing section selects the run trained above when available. Otherwise it
selects the previous successful main-only run. Its `checkpoints/best.pt` is the
470k-step checkpoint, with saved mean evaluation return 4299.41. This fallback
is labelled explicitly; it is not presented as a result of the new experiment.

Edit `VIEW_RUN_DIRECTORY` and `VIEW_CHECKPOINT` to select another trusted local
four-network checkpoint. Set `RUN_PREVIEW = True`. The loader uses the selected
checkpoint's own configuration and all four saved network weights. It does not
restore replay or optimizer state, resume training, or append artifacts to the
selected run. The viewer is marked unavailable for fresh training.

Playback uses deterministic main-Actor actions. The embedded JavaScript player
supports play/pause, frame stepping and looping, with no ffmpeg dependency.
`PREVIEW_FRAME_STRIDE=5` samples a frame every five environment steps; playback
FPS accounts for that stride. The displayed return is for this single preview
episode. If `PREVIEW_MAX_STEPS` cuts it short, it is a partial-episode return,
not the ten-episode evaluation score. The default 1000-step cap covers a normal
HalfCheetah-v5 episode. Viewing defaults to CPU and does not require retraining.

## Verification

Evidence is stored in `outputs/validation_lower_critic_lr_notebook_20261118/`.
Tests cover exact network/Adam/policy-RNG/replay equality with live plotting on
versus off, loading for viewing without resume, preview/animation, and the
one-factor preset. The notebook is delivered with training and preview disabled.
Only bounded implementation smokes are authorized during preparation; the full
500k experiment remains for the user to start.
