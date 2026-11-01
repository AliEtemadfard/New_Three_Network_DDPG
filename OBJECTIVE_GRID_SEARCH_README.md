# HalfCheetah Objective Grid Search Findings

## Experiment

Six CPU runs were trained for 500,000 environment steps with training seed 1. The learning rates were fixed at:

- Actor: `2.5e-6`
- Critic: `5e-4`
- Target critic: `5e-4`

The runs changed the TD coefficients, agreement coefficient, critic value coefficient, and actor update frequency.

## Results

| Rank | Configuration | Final return | Last-five mean | Evaluation AUC |
| ---: | --- | ---: | ---: | ---: |
| 1 | TD `1`, agreement `0`, value penalty `0`, actor frequency `1` | **2080** | **2062** | **664** |
| 2 | TD `1`, agreement `0.01`, value penalty `1e-4`, actor frequency `2` | 1988 | 1792 | 633 |
| 3 | TD `2`, agreement `0.01`, value penalty `1e-4`, actor frequency `1` | 1155 | 1069 | 147 |
| 4 | TD `1`, agreement `0`, value penalty `1e-4`, actor frequency `1` | 808 | 812 | 579 |
| 5 | TD `1`, agreement `0.01`, value penalty `0`, actor frequency `1` | 392 | 381 | 189 |
| 6 | TD `1`, agreement `0.01`, value penalty `1e-4`, actor frequency `1` | 363 | 325 | 122 |

## Main conclusions

- The best run removed both the critic agreement term and the critic value penalty.
- An agreement coefficient of `0.01` was not small in practice. In several runs, the agreement component became much larger than the TD component and limited learning.
- A constant value coefficient of `1e-4` could still restrict the growth of the critic values. Removing it improved the final return from about 808 to 2080 when agreement was already disabled.
- Updating the actor every two critic updates rescued the regularized configuration. This suggests that actor updates were too aggressive when agreement and value regularization were active.
- Increasing the TD coefficient from `1` to `2` helped late learning, but it was less effective than removing the dominating regularizers.
- TD `4` had already failed to produce stable policy improvement, so larger TD weights are not the preferred solution.

## Recommended fixed configuration

For the current constant-coefficient algorithm, the safest observed baseline is:

```python
actor_learning_rate = 2.5e-6
critic_learning_rate = 5e-4
target_critic_learning_rate = 5e-4

critic_td_coefficient = 1.0
target_td_coefficient = 1.0
critic_agreement_coefficient = 0.0
critic_value_coefficient = 0.0
target_consistency_coefficient = 0.1

actor_update_frequency = 1
critic_update_frequency = 1
target_critic_update_frequency = 1
```

This configuration reached about 2080 return and did not show the objective collapse seen in the earlier equal-distance experiments.

## Relation to the earlier 4000-return run

The earlier successful algorithm also removed the critic agreement term, but it did not remove critic value regularization from the start. It used an adaptive value coefficient that decayed linearly from `0.01` to `0` during 500,000 steps.

With agreement and value coefficients set to zero, the current objective becomes mathematically equal to the final zero-beta form of the earlier algorithm. It is not equal to the full training trajectory because the earlier run used non-zero beta during most of training. The earlier run also used CUDA, while this diagnostic grid used CPU.

The old adaptive-beta run reached about 3873 final return. The best constant-coefficient run reached about 2080. This suggests that removing harmful constant regularization prevents collapse, while the adaptive beta schedule may still provide useful early control before releasing the critic later in training.

## Limitation

Each configuration used one training seed. The ranking is useful for selecting the next baseline, but the recommended configuration should be repeated with at least three training seeds before treating it as a robust result.
