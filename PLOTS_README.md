# Current training figures

Runs write figures under `figures/`. The reference disables intermediate plotting
and generates final figures once at completion.

| Figure | Meaning |
|---|---|
| symmetric_objective_terms.png | Both squared residual terms in the shared Q loss |
| symmetric_residuals.png | Signed/absolute means and RMS of D and D-prime |
| critic_batch_q_outputs.png / target_batch_q_outputs.png | Current and next Q outputs on each independent minibatch |
| actor_mean_q_objective.png | Actor Q inputs, loss, disagreement and saturation |
| stochastic_actor_exploration.png | Learned std, measured policy entropy and sampled/mean saturation |
| q_action_entropy.png | Candidate-action Q entropy and weighted loss contribution, when active |
| q_rms_regularization.png | Effective beta, RMS Q, Bellman and penalty contributions, when active |
| gradient_norms.png | Actor and both Q gradient norms |
| stability_inequality.png / stability_actual_vs_predicted.png / stability_alignment_and_ratios.png | Held-out diagnostics including active Q penalties |
| evaluation_return.png | Deterministic evaluation across fixed seeds |

Residual means are not squared losses. Measured policy entropy is not an Actor
entropy bonus. Local stability diagnostics do not prove global convergence or
reward improvement. The grid ranks only completed combinations.
[Current formulas](docs/SHARED_FULL_RESIDUAL.md).
