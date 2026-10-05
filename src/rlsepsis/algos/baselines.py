"""
Baselines from prior work (blueprint Sect. 9.5) and the dead-end network (Sect. 9.3 ④).

  Discrete BCQ    Fujimoto et al. 2019
  Discrete IQL    Kostrikov et al. 2022
  AI Clinician    Komorowski et al. 2018 (750 k-means states, tabular policy iteration)
  Dead-end net    Fatemi et al. 2021 (reward −1 at death, γ = 1, Q_D ∈ [−1, 0])
"""

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans

from ..models.networks import N_ACTIONS, MLPClassifier, QNet


# ------------------------------------------------------------
# Discrete BCQ
# ------------------------------------------------------------

class BCQ(nn.Module):

    def __init__(self, in_dim, cfg, threshold):
        super().__init__()
        q = cfg["qnet"]
        self.q = QNet(in_dim, head="dueling", hidden=q["hidden"], layers=q["layers"])
        self.g = MLPClassifier(in_dim, N_ACTIONS, hidden=q["hidden"])
        self.threshold = threshold

    def allowed(self, s):
        p = torch.softmax(self.g(s), -1)
        return p / p.max(-1, keepdim=True).values > self.threshold

    def forward(self, s):
        """(1, B, 25) masked Q so it plugs into the shared evaluation code."""
        qv = self.q(s)
        return torch.where(self.allowed(s), qv, torch.full_like(qv, -1e8)).unsqueeze(0)


def train_bcq(data, cfg, device, seed=0, select=None, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    q = cfg["qnet"]
    model = BCQ(data.s.shape[1], cfg, cfg["baselines"]["bcq_threshold"]).to(device)
    target = copy.deepcopy(model)
    opt = torch.optim.Adam(model.parameters(), lr=q["lr"])
    best, best_state = -np.inf, None
    for step in range(1, q["train_steps"] + 1):
        b = data.batch(torch.as_tensor(rng.integers(0, data.n, q["batch_size"]), device=device))
        qv = model.q(b["s"])
        q_sa = qv.gather(1, b["a"][:, None]).squeeze(1)
        with torch.no_grad():
            nxt = model.q(b["s2"])
            nxt = torch.where(model.allowed(b["s2"]), nxt, torch.full_like(nxt, -1e8))
            a_star = nxt.argmax(1, keepdim=True)
            y = b["r"] + cfg["gamma"] * (1 - b["done"]) * target.q(b["s2"]).gather(1, a_star).squeeze(1)
        loss = F.mse_loss(q_sa, y) + F.cross_entropy(model.g(b["s"]), b["a"])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        if step % q["target_update"] == 0:
            target.load_state_dict(model.state_dict())
        if select is not None and (step % q["eval_every"] == 0 or step == q["train_steps"]):
            score = select(model)
            if score > best:
                best, best_state = score, copy.deepcopy(model.state_dict())
            log(f"      step {step:6d}  val FQE {score:8.3f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval()


# ------------------------------------------------------------
# Discrete IQL
# ------------------------------------------------------------

class IQL(nn.Module):

    def __init__(self, in_dim, cfg):
        super().__init__()
        q = cfg["qnet"]
        self.q = QNet(in_dim, head="dueling", hidden=q["hidden"], layers=q["layers"])
        self.v = MLPClassifier(in_dim, 1, hidden=q["hidden"])
        self.pi = MLPClassifier(in_dim, N_ACTIONS, hidden=q["hidden"])

    def forward(self, s):
        """Policy logits used as action scores (1, B, 25)."""
        return self.pi(s).unsqueeze(0)


def train_iql(data, cfg, device, seed=0, select=None, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    q, bl = cfg["qnet"], cfg["baselines"]
    model = IQL(data.s.shape[1], cfg).to(device)
    q_target = copy.deepcopy(model.q)
    opt = torch.optim.Adam(model.parameters(), lr=q["lr"])
    tau, beta = bl["iql_expectile"], bl["iql_temperature"]
    best, best_state = -np.inf, None
    for step in range(1, q["train_steps"] + 1):
        b = data.batch(torch.as_tensor(rng.integers(0, data.n, q["batch_size"]), device=device))
        with torch.no_grad():
            qt = q_target(b["s"]).gather(1, b["a"][:, None]).squeeze(1)
        v = model.v(b["s"]).squeeze(1)
        diff = qt - v
        v_loss = (torch.abs(tau - (diff < 0).float()) * diff ** 2).mean()
        with torch.no_grad():
            y = b["r"] + cfg["gamma"] * (1 - b["done"]) * model.v(b["s2"]).squeeze(1)
        q_loss = F.mse_loss(model.q(b["s"]).gather(1, b["a"][:, None]).squeeze(1), y)
        w = torch.exp(beta * (qt - v.detach())).clamp(max=100.0)
        pi_loss = (w * F.cross_entropy(model.pi(b["s"]), b["a"], reduction="none")).mean()
        loss = v_loss + q_loss + pi_loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        with torch.no_grad():                                   # Polyak target for Q
            for p, pt in zip(model.q.parameters(), q_target.parameters()):
                pt.mul_(0.995).add_(0.005 * p)
        if select is not None and (step % q["eval_every"] == 0 or step == q["train_steps"]):
            score = select(model)
            if score > best:
                best, best_state = score, copy.deepcopy(model.state_dict())
            log(f"      step {step:6d}  val FQE {score:8.3f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval()


# ------------------------------------------------------------
# SPIBB-DQN (Laroche et al. 2019) — safe policy improvement
# ------------------------------------------------------------

def spibb_policy(q, pib, n_sa, n_wedge):
    """
    Π_b-SPIBB: doses with too little data (n(s,a) < N∧) keep the clinician's probability;
    the remaining mass goes to the best well-supported dose. Works on numpy or torch.
    """
    lib = torch if isinstance(q, torch.Tensor) else np
    boot = n_sa < n_wedge
    keep = lib.where(boot, pib, lib.zeros_like(pib))
    free = 1.0 - keep.sum(-1)
    q_free = lib.where(boot, lib.full_like(q, -1e9), q)
    best = q_free.argmax(-1)
    if lib is torch:
        greedy = F.one_hot(best, N_ACTIONS).to(q.dtype)
        all_boot = boot.all(-1, keepdim=True)
    else:
        greedy = np.eye(N_ACTIONS, dtype=q.dtype)[best]
        all_boot = boot.all(-1, keepdims=True)
    pi = keep + free[..., None] * greedy
    return lib.where(all_boot, pib, pi)


class SPIBB(nn.Module):

    def __init__(self, in_dim, cfg):
        super().__init__()
        q = cfg["qnet"]
        self.q = QNet(in_dim, head="dueling", hidden=q["hidden"], layers=q["layers"])

    def forward(self, s):
        return self.q(s).unsqueeze(0)


def train_spibb(data, cfg, device, n_wedge, seed=0, select=None, log=print):
    """data must carry extras 'nhat' and 'pib' (for s and s')."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    q = cfg["qnet"]
    model = SPIBB(data.s.shape[1], cfg).to(device)
    target = copy.deepcopy(model)
    opt = torch.optim.Adam(model.parameters(), lr=q["lr"])
    best, best_state = -np.inf, None
    for step in range(1, q["train_steps"] + 1):
        b = data.batch(torch.as_tensor(rng.integers(0, data.n, q["batch_size"]), device=device))
        q_sa = model.q(b["s"]).gather(1, b["a"][:, None]).squeeze(1)
        with torch.no_grad():
            pi2 = spibb_policy(model.q(b["s2"]), b["pib2"], b["nhat2"][:, None] * b["pib2"],
                               n_wedge)
            y = b["r"] + cfg["gamma"] * (1 - b["done"]) * (pi2 * target.q(b["s2"])).sum(1)
        loss = F.mse_loss(q_sa, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        if step % q["target_update"] == 0:
            target.load_state_dict(model.state_dict())
        if select is not None and (step % q["eval_every"] == 0 or step == q["train_steps"]):
            score = select(model)
            if score > best:
                best, best_state = score, copy.deepcopy(model.state_dict())
            log(f"      step {step:6d}  val FQE {score:8.3f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval()


# ------------------------------------------------------------
# Dead-end network (Fatemi et al. 2021)
# ------------------------------------------------------------

class DeadEnd(nn.Module):

    def __init__(self, in_dim, cfg):
        super().__init__()
        q = cfg["qnet"]
        self.q = QNet(in_dim, head="dueling", hidden=q["hidden"], layers=q["layers"])

    def forward(self, s):
        """Q_D(s, ·) ∈ [−1, 0]; −Q_D estimates the risk of death after each dose."""
        return -torch.sigmoid(self.q(s)).unsqueeze(0)


def train_deadend(data, cfg, device, seed=0, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    q = cfg["qnet"]
    model = DeadEnd(data.s.shape[1], cfg).to(device)
    target = copy.deepcopy(model)
    opt = torch.optim.Adam(model.parameters(), lr=q["lr"])
    for step in range(1, cfg["deadend"]["train_steps"] + 1):
        b = data.batch(torch.as_tensor(rng.integers(0, data.n, q["batch_size"]), device=device))
        r = -(b["done"] * b["died"])                              # −1 on the death transition
        qd = model(b["s"])[0].gather(1, b["a"][:, None]).squeeze(1)
        with torch.no_grad():
            a_star = model(b["s2"])[0].argmax(1, keepdim=True)
            y = r + (1 - b["done"]) * target(b["s2"])[0].gather(1, a_star).squeeze(1)  # γ = 1
            y = y.clamp(-1.0, 0.0)
        loss = F.mse_loss(qd, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % q["target_update"] == 0:
            target.load_state_dict(model.state_dict())
        if step % 2000 == 0:
            log(f"      dead-end step {step:6d}  loss {loss.item():.4f}")
    return model.eval()


# ------------------------------------------------------------
# AI Clinician (Komorowski et al. 2018)
# ------------------------------------------------------------

class AIClinician:
    """
    k-means (750) state clustering of the snapshot features, empirical transition
    model with two absorbing states (survive +15, die −15), tabular policy
    iteration with γ = 0.99. Actions taken < 5 times in a cluster are not allowed.
    """

    MIN_COUNT = 5

    def __init__(self, n_clusters, gamma, terminal, seed=0):
        self.k, self.gamma, self.terminal, self.seed = n_clusters, gamma, terminal, seed

    def fit(self, X, d, log=print):
        valid = d["valid"] > 0
        states = X[valid]
        self.k = int(min(self.k, max(10, len(states) // 20)))
        self.km = MiniBatchKMeans(self.k, random_state=self.seed, n_init=3,
                                  batch_size=4096).fit(states)
        lab = np.full(valid.shape, -1)
        lab[valid] = self.km.labels_

        K, A = self.k, N_ACTIONS
        SURV, DIE = K, K + 1
        counts = np.zeros((K, A, K + 2))
        for i in range(len(d["length"])):
            T = d["length"][i]
            for t in range(T):
                s, a = lab[i, t], d["a"][i, t]
                s2 = lab[i, t + 1] if t + 1 < T else (DIE if d["died"][i] else SURV)
                counts[s, a, s2] += 1

        n_sa = counts.sum(-1)
        self.allowed = n_sa >= self.MIN_COUNT
        P = counts / np.maximum(n_sa[..., None], 1)
        R = np.zeros(K + 2)
        R[SURV], R[DIE] = self.terminal, -self.terminal

        V = np.zeros(K + 2)
        for it in range(2000):
            Q = (P * (R[None, None, :] + self.gamma * np.r_[V[:K], 0, 0][None, None, :])).sum(-1)
            Q = np.where(self.allowed, Q, -np.inf)
            V_new = np.where(self.allowed.any(1), Q.max(1), 0.0)
            if np.max(np.abs(V_new - V[:K])) < 1e-6:
                break
            V[:K] = V_new
        self.Q = Q
        clin = n_sa.argmax(1)
        self.policy = np.where(self.allowed.any(1), np.nan_to_num(Q, nan=-1e9, neginf=-1e9).argmax(1),
                               clin)
        log(f"    AI Clinician: {self.k} clusters, policy iteration converged in {it + 1} sweeps")
        return self

    def actions(self, X, d):
        valid = d["valid"] > 0
        A = np.zeros(valid.shape, np.int64)
        A[valid] = self.policy[self.km.predict(X[valid])]
        return A
