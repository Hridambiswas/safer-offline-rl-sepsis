"""
Off-policy evaluation (blueprint Sect. 10.1).

All estimates use the ORIGINAL TERMINAL-ONLY return (±15 at the end, discounted),
so policies trained with different rewards are compared on the same scale.

  WIS  (Eq. 18) with effective sample size
  FQE  (Eq. 19) fitted on the evaluation data
  WDR  (Eq. 20) weighted doubly robust, using FQE for Q̂ / V̂
  95 % bootstrap confidence intervals over patients
"""

import copy

import numpy as np
import torch
import torch.nn.functional as F

from ..models.networks import N_ACTIONS, ResidualMLP


def returns(d, gamma):
    """Discounted terminal-only return per trajectory."""
    T = d["length"]
    last = d["r_terminal"][np.arange(len(T)), T - 1]
    return (gamma ** (T - 1)) * last


def importance_ratios(pi_e, pi_b, d):
    """
    Per-step cumulative ratios ρ_{0:t} (N,T); constant after the trajectory ends.
    float64: products over 18 steps overflow float32 (ESS = inf / inf = NaN).
    """
    a = d["a"]
    pe = np.take_along_axis(pi_e, a[..., None], -1)[..., 0].astype(np.float64)
    pb = np.take_along_axis(pi_b, a[..., None], -1)[..., 0].astype(np.float64)
    ratio = np.where(d["valid"] > 0, pe / pb, 1.0)
    return np.cumprod(ratio, axis=1)


def wis(rho_full, G):
    w = rho_full
    value = float((w * G).sum() / w.sum()) if w.sum() > 0 else float("nan")
    ess = float(w.sum() ** 2 / (w ** 2).sum()) if (w ** 2).sum() > 0 else 0.0
    return value, ess


# ------------------------------------------------------------
# Fitted Q-Evaluation
# ------------------------------------------------------------

class FQENet(torch.nn.Module):

    def __init__(self, in_dim, hidden=256):
        super().__init__()
        self.body = ResidualMLP(in_dim, hidden, layers=2)
        self.out = torch.nn.Linear(hidden, N_ACTIONS)

    def forward(self, x):
        return self.out(self.body(x))


def fqe(S, d, pi_e, gamma, device, steps=10000, batch=512, lr=3e-4, target_every=None, seed=0):
    """
    Fit Q^{π_e} on the evaluation trajectories with the terminal-only reward:
      Q_{k+1} = argmin E[(Q(s,a) − r − γ Σ_a' π_e(a'|s') Q_k(s',a'))²]
    Returns (Q̂ (N,T,25), V̂ (N,T)) for every step.

    The target is refreshed often enough for ≥ 40 backups whatever the step budget,
    so the terminal outcome propagates through all 18 decision steps.
    """
    if target_every is None:
        target_every = max(25, steps // 40)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    valid = d["valid"] > 0
    i, t = np.nonzero(valid)
    T = d["length"]
    last = t == T[i] - 1
    t2 = np.minimum(t + 1, valid.shape[1] - 1)

    to = lambda x: torch.as_tensor(x, device=device)  # noqa: E731
    s, s2 = to(S[i, t].astype(np.float32)), to(S[i, t2].astype(np.float32))
    a = to(d["a"][i, t].astype(np.int64))
    r = to(d["r_terminal"][i, t].astype(np.float32))
    done = to(last.astype(np.float32))
    p2 = to(pi_e[i, t2].astype(np.float32))

    net = FQENet(S.shape[-1]).to(device)
    target = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n = len(a)
    for step in range(1, steps + 1):
        b = to(rng.integers(0, n, batch))
        with torch.no_grad():
            y = r[b] + gamma * (1 - done[b]) * (p2[b] * target(s2[b])).sum(1)
        loss = F.mse_loss(net(s[b]).gather(1, a[b][:, None]).squeeze(1), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % target_every == 0:
            target.load_state_dict(net.state_dict())

    with torch.no_grad():
        flat = to(S.reshape(-1, S.shape[-1]).astype(np.float32))
        Q = torch.cat([net(flat[k:k + 8192]) for k in range(0, len(flat), 8192)]).cpu().numpy()
    Q = Q.reshape(S.shape[:2] + (N_ACTIONS,))
    V = (pi_e * Q).sum(-1)
    return Q, V


# ------------------------------------------------------------
# Weighted doubly robust (Thomas & Brunskill 2016)
# ------------------------------------------------------------

def wdr_parts(Q, V, d):
    """Per-step pieces of WDR (computed once, reused across bootstrap resamples)."""
    valid = d["valid"] > 0
    r = np.where(valid, d["r_terminal"], 0.0)
    q_sa = np.where(valid, np.take_along_axis(Q, d["a"][..., None], -1)[..., 0], 0.0)
    v = np.where(valid, V, 0.0)
    return r, q_sa, v


def wdr_from_parts(rho, r, q_sa, v, gamma):
    N, T = rho.shape
    w = rho / rho.sum(0, keepdims=True)
    w_prev = np.concatenate([np.full((N, 1), 1.0 / N), w[:, :-1]], axis=1)
    disc = gamma ** np.arange(T)[None, :]
    return float((disc * w * r).sum() - (disc * (w * q_sa - w_prev * v)).sum())


def wdr(rho, Q, V, d, gamma):
    """
    V_WDR = Σ_i Σ_t γ^t w_t r_t − Σ_i Σ_t γ^t (w_t Q̂(s_t,a_t) − w_{t−1} V̂(s_t))
    w_t = ρ_{0:t} / Σ_j ρ_{0:t}^(j),  w_{−1} = 1/n.
    Ended trajectories are absorbing (r = Q̂ = V̂ = 0) with their final ratio.
    """
    return wdr_from_parts(rho, *wdr_parts(Q, V, d), gamma)


# ------------------------------------------------------------
# Full OPE with paired bootstrap CIs
# ------------------------------------------------------------

def boot_indices(n, n_boot, boot_seed=0):
    """Resample indices shared by every method on a split -> paired comparisons."""
    return np.random.default_rng(boot_seed).integers(0, n, size=(n_boot, n))


def clinician_reference(S_fqe, d, pi_b, gamma, device, fqe_steps, seed=0):
    """
    The clinicians' policy π̂_b evaluated with the SAME estimators as every method (ρ ≡ 1,
    FQE of π̂_b, WDR with that FQE). Differences to it cancel the bias the estimators share
    (e.g. FQE error), which the difference to the observed mortality does not.
    """
    Q, V = fqe(S_fqe, d, pi_b, gamma, device, steps=fqe_steps, seed=seed)
    _, q_sa, v = wdr_parts(Q, V, d)
    return {"q_sa": q_sa, "v": v, "V0": V[:, 0]}


def _estimates(b, G, rho, rho_full, r, q_sa, v, V0, gamma, ref):
    """Every estimator on the trajectories b (one bootstrap resample, or all of them)."""
    e = {"WIS": wis(rho_full[b], G[b])[0], "FQE": float(V0[b].mean()),
         "WDR": wdr_from_parts(rho[b], r[b], q_sa[b], v[b], gamma), "Observed": float(G[b].mean())}
    if ref is not None:
        e["WIS_ref"] = e["Observed"]                       # ρ ≡ 1 for the clinicians' policy
        e["FQE_ref"] = float(ref["V0"][b].mean())
        e["WDR_ref"] = wdr_from_parts(np.ones_like(rho[b]), r[b], ref["q_sa"][b], ref["v"][b],
                                      gamma)
    return e


def _paired(point, boots, ref):
    """
    CIs, and the paired differences on identical resamples:
      d<k> = V̂_k(π_e) − observed return              (P_better_<k>)
      r<k> = V̂_k(π_e) − V̂_k(π̂_b), same estimator    (P_better_r<k>)
    > 0 means better than clinicians.
    """
    out = {}
    for k in ("WIS", "FQE", "WDR"):
        lo, hi = np.nanpercentile(boots[k], [2.5, 97.5])
        out[f"{k}_lo"], out[f"{k}_hi"] = float(lo), float(hi)
        pairs = [("d", "Observed")] + ([("r", f"{k}_ref")] if ref is not None else [])
        for p, base in pairs:
            delta = boots[k] - boots[base]
            out[f"{p}{k}"] = point[k] - point[base]
            out[f"{p}{k}_lo"], out[f"{p}{k}_hi"] = (float(x) for x in
                                                    np.nanpercentile(delta, [2.5, 97.5]))
            out[f"P_better_{k}" if p == "d" else f"P_better_r{k}"] = float(np.nanmean(delta > 0))
    return out


def _boot(args, n, n_boot, boot_seed, keys):
    bs = [_estimates(b, *args) for b in boot_indices(n, n_boot, boot_seed)]
    return {k: (np.asarray([x[k] for x in bs], float) if bs else np.full(1, np.nan)) for k in keys}


def _delta_replicates(boots, ref):
    """Bootstrap replicates of every paired difference (d<k>, r<k>), for combining over seeds."""
    out = {}
    for k in ("WIS", "FQE", "WDR"):
        out[f"d{k}"] = boots[k] - boots["Observed"]
        if ref is not None:
            out[f"r{k}"] = boots[k] - boots[f"{k}_ref"]
    return out


def combine_seeds(points, replicates, n_draws=20000, seed=0):
    """
    Seed-averaged estimate with a 95 % interval that includes BOTH patient sampling and the
    variability between seeds (FQE re-fits, and training randomness for learned policies):

      Δ̄ = mean_k Δ_k
      patient sampling: the bootstrap replicates are paired across seeds (identical resamples),
                        so the replicate of the seed mean is mean_k Δ_k^(b)
      between seeds:    s² / K,  s² = sample variance of Δ_k (patients fixed, so this is pure
                        fit / training noise); its uncertainty with K − 1 d.f. is carried by a
                        Student-t draw
      interval: percentiles of  mean_k Δ_k^(b) + sqrt(s²/K) · t_{K−1}

    points (K,), replicates (K, B). Returns dict(mean, lo, hi, p_better, sd_boot, sd_between, K).
    """
    points = np.asarray(points, float)
    reps = np.asarray(replicates, float)
    K = len(points)
    boot_mean = np.nanmean(reps, axis=0)
    boot_mean = boot_mean[np.isfinite(boot_mean)]
    rng = np.random.default_rng(seed)
    draws = rng.choice(boot_mean, n_draws) if len(boot_mean) else np.full(n_draws, np.nan)
    s2 = float(np.var(points, ddof=1)) if K > 1 else 0.0
    if K > 1:
        draws = draws + np.sqrt(s2 / K) * rng.standard_t(K - 1, n_draws)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return {"mean": float(points.mean()), "lo": float(lo), "hi": float(hi),
            "p_better": float(np.nanmean(draws > 0)),
            "sd_boot": float(np.std(boot_mean, ddof=1)) if len(boot_mean) > 1 else float("nan"),
            "sd_between": float(np.sqrt(s2)), "K": K}


def evaluate(S_fqe, d, pi_e, pi_b, gamma, device, fqe_steps, n_boot=500, seed=0, boot_seed=0,
             ref=None):
    """
    Point estimates and 95 % bootstrap CIs of WIS, FQE and WDR, plus the PAIRED differences
    to the clinicians on the same resampled patients (see _paired); ref = clinician_reference()
    adds the same-estimator differences.
    Returns (summary dict, aux dict with per-trajectory pieces for subgroup analysis).
    """
    G = returns(d, gamma)
    rho = importance_ratios(pi_e, pi_b, d)
    rho_full = rho[np.arange(len(G)), d["length"] - 1]
    Q, V = fqe(S_fqe, d, pi_e, gamma, device, steps=fqe_steps, seed=seed)
    V0 = V[:, 0]
    r, q_sa, v = wdr_parts(Q, V, d)

    args = (G, rho, rho_full, r, q_sa, v, V0, gamma, ref)
    point = _estimates(np.arange(len(G)), *args)
    boots = _boot(args, len(G), n_boot, boot_seed, list(point))
    point.update({"ESS": wis(rho_full, G)[1], "N": int(len(G))})
    point.update(_paired(point, boots, ref))
    aux = {"rho": rho, "Q": Q, "V": V, "G": G, "V0": V0,
           "replicates": _delta_replicates(boots, ref)}
    return point, aux


def subset_estimates(aux, d, mask, gamma, ref=None, n_boot=0, boot_seed=0):
    """
    WIS / FQE / WDR and observed return on a subgroup of trajectories (no refit). With n_boot,
    also the paired differences to the clinicians with 95 % CIs, resampling patients WITHIN
    the subgroup (identical resamples for every method -> paired across methods too).
    """
    idx = np.where(mask)[0]
    if len(idx) < 20:
        return None
    sub = {"valid": d["valid"][idx], "r_terminal": d["r_terminal"][idx], "a": d["a"][idx]}
    rho = aux["rho"][idx]
    rho_full = rho[np.arange(len(idx)), d["length"][idx] - 1]
    r, q_sa, v = wdr_parts(aux["Q"][idx], aux["V"][idx], sub)
    sref = None if ref is None else {k: ref[k][idx] for k in ("q_sa", "v", "V0")}
    args = (aux["G"][idx], rho, rho_full, r, q_sa, v, aux["V0"][idx], gamma, sref)
    out = _estimates(np.arange(len(idx)), *args)
    if n_boot:
        boots = _boot(args, len(idx), n_boot, boot_seed, list(out))
        out.update(_paired(out, boots, sref))
        out["_replicates"] = _delta_replicates(boots, sref)     # stripped before JSON
    return {"n": int(len(idx)), **out}
