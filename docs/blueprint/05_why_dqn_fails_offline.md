# 4.2 Why ordinary deep Q-learning fails offline

The Q-function $Q(s,a)$ is the expected total future reward if we give dose $a$ now and act well
afterwards. Deep Q-learning minimises the Bellman error (double-DQN form):

$$\mathcal{L}_{\mathrm{DQN}}(\theta) = \mathbb{E}_{(s,a,r,s')\sim\mathcal{D}}\Big[\big(Q_\theta(s,a) - r - \gamma(1-d)\,Q_{\bar\theta}(s', \arg\max_{a'} Q_\theta(s',a'))\big)^2\Big] \tag{2}$$

where $\mathcal{D}$ is the dataset, $d$ marks the end of a stay and $\bar\theta$ is a slowly updated
target network. The $\max_{a'}$ picks whichever action *looks* best — including actions doctors never
took, whose values are pure extrapolation. Errors are then copied backwards through time
(overestimation).

> DQN is like a student who assumes every exam question they never practised will be easy.

In this repository the Dueling DDQN baseline (Raghu et al. 2017) implements Eq. 2 with no
conservatism (`alpha_mode=None` in [`algos/q_learning.py`](../../src/rlsepsis/algos/q_learning.py)).
