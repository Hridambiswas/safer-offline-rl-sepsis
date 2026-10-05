"""
Offline Q-learning family (blueprint Sect. 4.2–8).

One trainer covers:
  Dueling double DQN (Raghu et al. 2017)            alpha = 0
  CQL, global α (Kumar 2020; Kaushik 2022 spec)     Eq. 3
  Factored CQL (Tang et al. 2022)                   factored head
  Proposed:
    A  potential-based shaped reward                Eq. 5 (chosen via reward key)
    B  coverage-adaptive α(s)                       Eq. 8–9 (density or ensemble std)
    C  dose-distance-aware penalty                  Eq. 13
    Q-ensemble (M = 5) with uncertainty penalty κ   Eq. 15
Full objective, Eq. 14:
  L = E[(Q(s,a) − R − γ(1−d) Q̄(s', a*))²] + E[α(s) (log Σ_a' exp(Q(s,a') + d(a',a)) − Q(s,a))]
"""

import copy

import numpy as np
import torch
import torch.nn.functional as F

from ..models.networks import N_ACTIONS, N_BINS, QEnsemble


# ------------------------------------------------------------
# Transition dataset
# ------------------------------------------------------------

class Transitions:
    """
    Flattened (s, a, r, s', done) from padded trajectories and a state array S (N,T,D).
    extras: optional per-step arrays (N,T,...) such as coverage n̂ ('nhat') or clinician
    probabilities ('pib'); stored for s (key) and for s' (key + '2').
    """

    def __init__(self, S, d, reward_key, extras=None):
        valid = d["valid"] > 0
        N, T = valid.shape
        self.idx = np.argwhere(valid)                          # (n, 2) -> (i, t)
        i, t = self.idx[:, 0], self.idx[:, 1]
        last = t == d["length"][i] - 1
        t_next = np.minimum(t + 1, T - 1)
        self.s = S[i, t].astype(np.float32)
        self.s2 = S[i, t_next].astype(np.float32)
        self.a = d["a"][i, t].astype(np.int64)
        self.r = d[reward_key][i, t].astype(np.float32)
        self.done = last.astype(np.float32)
        self.died = d["died"][i].astype(np.float32)
        self.n = len(self.a)
        self.keys = ["s", "s2", "a", "r", "done", "died"]
        for k, arr in (extras or {}).items():
            setattr(self, k, arr[i, t].astype(np.float32))
            setattr(self, k + "2", arr[i, t_next].astype(np.float32))
            self.keys += [k, k + "2"]

    def to(self, device):
        self.t = {k: torch.as_tensor(getattr(self, k), device=device) for k in self.keys}
        return self

    def batch(self, idx):
        return {k: v[idx] for k, v in self.t.items()}


def dose_distance(lambda_f, lambda_v):
    """d(a', a) = λ_f |f − f'| + λ_v |v − v'|  as a (25, 25) matrix indexed [a, a']."""
    a = np.arange(N_ACTIONS)
    f, v = a % N_BINS, a // N_BINS
    D = lambda_f * np.abs(f[:, None] - f[None, :]) + lambda_v * np.abs(v[:, None] - v[None, :])
    return D.astype(np.float32)


# ------------------------------------------------------------
# Coverage-adaptive α(s) — density estimator (Eq. 9)
# ------------------------------------------------------------

def density_alpha(n_hat, cfg):
    """
    Eq. 9:  u(s) = clip( sqrt( n̄ / n̂(s) ), c_min, c_max ),   α(s) = α0 u(s) / E[u]
    n̂(s) from the coverage model (models/coverage.py); average caution stays α0.
    """
    c = cfg["cql"]
    u = np.clip(np.sqrt(n_hat.mean() / n_hat), c["c_min"], c["c_max"])
    return (c["alpha0"] * u / u.mean()).astype(np.float32)


def bound_alpha(q_s, pib, n_hat, alpha0, c_min, c_max):
    """
    Contribution B, bound-matched (Prop. 2):  α*(s) = ε(s) / D_CQL(s), with
      ε(s)      = E_{a∼π}[ 1 / sqrt(|D(s,a)|) ],   |D(s,a)| ≈ n̂(s) · π̂_b(a|s)   (action-aware)
      D_CQL(s)  = Σ_a π(a|s) ( π(a|s) / π̂_b(a|s) − 1 )
      π         = softmax Q(s,·), the policy implied by the CQL regulariser.
    Normalised so the batch-average caution equals α0 (fair comparison with global α).
    The constant C·R_max/(1−γ) cancels in the normalisation.
    """
    with torch.no_grad():
        pi = torch.softmax(q_s, dim=-1)
        eps = (pi / torch.sqrt(n_hat[:, None] * pib)).sum(-1)
        dcql = (pi * (pi / pib - 1.0)).sum(-1).clamp(min=1e-3)
        a_star = eps / dcql
        u = (a_star / a_star.mean()).clamp(c_min, c_max)
        return alpha0 * u / u.mean()


# ------------------------------------------------------------
# Trainer
# ------------------------------------------------------------

def train_q(spec, data, cfg, device, seed=0, select=None, log=print):
    """
    spec keys: head ('plain'|'dueling'|'factored'), interaction (bool), ensemble (int),
               alpha_mode (None|'global'|'density'|'ensemble'|'bound'), alpha0, dose_aware,
               lambda_f, lambda_v, steps
    data: Transitions (already .to(device)) with extras 'nhat' and 'pib' for density/bound α
    select: callable(model) -> validation score (higher is better) for checkpoint selection
    """
    q = cfg["qnet"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    M = spec.get("ensemble", 1)
    model = QEnsemble(M, data.s.shape[1], head=spec["head"],
                      interaction=spec.get("interaction", True),
                      hidden=q["hidden"], layers=q["layers"]).to(device)
    target = copy.deepcopy(model)
    opt = torch.optim.Adam(model.parameters(), lr=q["lr"])
    gamma = cfg["gamma"]

    D = torch.as_tensor(dose_distance(spec.get("lambda_f", 0.0), spec.get("lambda_v", 0.0)),
                        device=device)
    alpha_mode = spec.get("alpha_mode")
    alpha0 = spec.get("alpha0", cfg["cql"]["alpha0"])
    alpha_t = (torch.as_tensor(density_alpha(data.nhat, cfg), device=device)
               if alpha_mode == "density" else None)
    c = cfg["cql"]

    steps = spec.get("steps", q["train_steps"])
    best_score, best_state, history = -np.inf, None, []
    B = q["batch_size"]

    for step in range(1, steps + 1):
        loss = 0.0
        # bootstrapped mini-batches: an independent batch per ensemble member
        idx = torch.as_tensor(rng.integers(0, data.n, size=(M, B)), device=device)
        for m in range(M):
            b = data.batch(idx[m])
            qm = model.members[m](b["s"])
            q_sa = qm.gather(1, b["a"][:, None]).squeeze(1)
            with torch.no_grad():
                a_star = model.members[m](b["s2"]).argmax(1, keepdim=True)          # double Q
                q_next = target.members[m](b["s2"]).gather(1, a_star).squeeze(1)
                y = b["r"] + gamma * (1 - b["done"]) * q_next
            td = F.mse_loss(q_sa, y)

            if alpha_mode is None:
                pen = torch.zeros((), device=device)
            else:
                d_row = D[b["a"]] if spec.get("dose_aware") else 0.0
                penalty = torch.logsumexp(qm + d_row, dim=1) - q_sa
                if alpha_mode == "global":
                    a_s = alpha0
                elif alpha_mode == "density":
                    a_s = alpha_t[idx[m]]
                elif alpha_mode == "bound":
                    a_s = bound_alpha(qm.detach(), b["pib"], b["nhat"], alpha0,
                                      c["c_min"], c["c_max"])
                elif alpha_mode == "ensemble":
                    with torch.no_grad():
                        u = model(b["s"]).max(-1).values.std(0)                       # (B,)
                        u = (u / u.mean().clamp(min=1e-6)).clamp(c["c_min"], c["c_max"])
                        a_s = alpha0 * u / u.mean()
                pen = (a_s * penalty).mean()

            loss = loss + td + pen + q["interaction_weight_decay"] * model.members[m].interaction_l2()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()

        if step % q["target_update"] == 0:
            target.load_state_dict(model.state_dict())

        if select is not None and (step % q["eval_every"] == 0 or step == steps):
            score = select(model)
            history.append({"step": step, "loss": float(loss.item()) / M, "val_score": score})
            if score > best_score:
                best_score, best_state = score, copy.deepcopy(model.state_dict())
            log(f"      step {step:6d}  loss {loss.item() / M:9.4f}  val FQE {score:8.3f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history


@torch.no_grad()
def q_values(model, S, device, batch=8192):
    """S (..., D) -> mean (..., 25), std (..., 25) over ensemble members."""
    shape = S.shape[:-1]
    flat = S.reshape(-1, S.shape[-1])
    mus, sds = [], []
    for s in range(0, len(flat), batch):
        q = model(torch.as_tensor(flat[s:s + batch], device=device))
        mus.append(q.mean(0).cpu().numpy())
        sds.append(q.std(0).cpu().numpy() if q.shape[0] > 1 else np.zeros_like(q[0].cpu().numpy()))
    mu = np.concatenate(mus).reshape(*shape, N_ACTIONS)
    sd = np.concatenate(sds).reshape(*shape, N_ACTIONS)
    return mu, sd


def greedy_actions(q_mean, q_std, kappa=0.0, q_dead=None, delta=None):
    """
    Eq. 15: argmax_{a ∈ A_safe} [ Q̄(s,a) − κ σ_Q(s,a) ],  A_safe = {a : Q_D(s,a) > −δ}.
    If every dose is flagged, fall back to the least risky dose.
    """
    score = q_mean - kappa * q_std
    if q_dead is not None and delta is not None:
        safe = q_dead > -delta
        score = np.where(safe, score, -np.inf)
        none_safe = ~safe.any(-1)
        a = score.argmax(-1)
        a[none_safe] = q_dead[none_safe].argmax(-1)
        return a
    return score.argmax(-1)


def epsilon_greedy(actions, eps):
    """(N,T) greedy actions -> (N,T,25) ε-greedy probabilities (Sect. 10.1)."""
    P = np.full(actions.shape + (N_ACTIONS,), eps / N_ACTIONS, np.float32)
    np.put_along_axis(P, actions[..., None], 1 - eps + eps / N_ACTIONS, axis=-1)
    return P


def anchored_policy(q_mean, q_std, pib, nhat, kappa, tau, n_min, q_dead=None, delta=None,
                    margin=0.0):
    """
    Final decision rule (blueprint Eq. 15 + Contribution D).

    1. Pessimistic score       S(s,a) = Q̄(s,a) − κ σ_Q(s,a)
    2. Safe doses              A_safe = {a : Q_D(s,a) > −δ}           (dead-end filter)
    3. Behaviour-anchored      π(a|s) ∝ π̂_b(a|s) · exp( S(s,a) / τ ),  a ∈ A_safe
       — the closed-form solution of the KL-regularised CQL objective (Eq. 11 with
       R(μ) = −KL(μ ‖ π̂_b)); keeps importance ratios bounded, so OPE stays reliable.
    4. Certified deferral (D)  follow the clinician (π = π̂_b) unless the data cover the
       state (n̂(s) ≥ n_min) AND the best safe dose beats the clinician's expected score:
       max_{a∈A_safe} S(s,a) − Σ_a π̂_b(a|s) S(s,a) > margin.
    Returns (π (...,25), defer mask (...)).
    """
    score = q_mean - kappa * q_std
    safe = np.ones_like(score, dtype=bool)
    if q_dead is not None and delta is not None:
        safe = q_dead > -delta
        none = ~safe.any(-1)
        safe[none] = np.eye(score.shape[-1], dtype=bool)[q_dead[none].argmax(-1)]

    logits = np.log(pib) + (score - score.max(-1, keepdims=True)) / tau
    logits = np.where(safe, logits, -np.inf)
    logits -= logits.max(-1, keepdims=True)
    pi = np.exp(logits)
    pi /= pi.sum(-1, keepdims=True)

    best_safe = np.where(safe, score, -np.inf).max(-1)
    clinician = (pib * score).sum(-1)
    defer = (nhat < n_min) | (best_safe - clinician <= margin)
    pi = np.where(defer[..., None], pib, pi)
    return pi.astype(np.float32), defer
