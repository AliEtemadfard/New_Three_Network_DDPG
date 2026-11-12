# Algorithm B

The Actor and the two Q networks have separate parameters and Adam optimizers.

## Policy and Actor objective

$$
\ell_\theta(s)=\operatorname{clip}(h_\theta(s),\ell_{\min},\ell_{\max}),\quad
\sigma_\theta(s)=e^{\ell_\theta(s)},\quad \epsilon\sim\mathcal{N}(0,I),
$$

$$
u=\mu_\theta(s)+\sigma_\theta(s)\odot\epsilon,\qquad
a_\theta(s,\epsilon)=b+c\odot\tanh(u).
$$

Here $b$ and $c$ are the action bias and scale. The mean and log std depend on the
state. Initial std is $0.1$; the reference log-std bounds are $[-5, 2]$.

$$
J_\theta=\mathbb E_{s,\epsilon}[\min(Q_c(s,a_\theta),Q_t(s,a_\theta))],
\qquad L_\theta=-J_\theta.
$$

The Q weights are fixed for the Actor gradient. Reparameterized gradients pass
through action, $\tanh$, mean and std. At a hard-clipped log-std output, its clipping
derivative is zero. No entropy bonus or Q regularizer is used.

## Independent cross-bootstrap Q updates

Sample a next action $a'$ from the same policy. For separate replay minibatches:

$$
y_c=r+\gamma m\operatorname{sg}[Q_t(s',a')],\quad
L_c=\tfrac12\mathbb E[(y_c-Q_c(s,a))^2],
$$

$$
y_t=r+\gamma m\operatorname{sg}[Q_c(s',a')],\quad
L_t=\tfrac12\mathbb E[(y_t-Q_t(s,a))^2].
$$

$\operatorname{sg}$ means stop-gradient. The mask $m$ is zero for true termination and one for
truncation. Each Q uses its own minibatch. Actor states come from the Critic
minibatch. All three gradient directions use the weights before any optimizer
step. The Target Critic is independently optimized; it is not a Polyak copy.

Training behavior samples the policy after 25k uniform-random warmup actions.
There is no added external noise. Evaluation uses $b+c\odot\tanh(\mu_\theta(s))$ without
sampling. The reference uses $\gamma=0.99$, batch size $256$ and two 256-unit ReLU layers.
