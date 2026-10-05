"""
A controlled sepsis-like simulator for METHOD VALIDATION ONLY (goal G3). Nothing here is clinical
evidence: results from it are reported separately and never mixed with MIMIC-IV / eICU results.

Why a simulator: on real data the value of a new policy can only be estimated (off-policy). Here every
policy can be run on fresh simulated patients, so the true mortality is known and the estimators, the
certificate (Theorems 1–2) and Contributions B–D can be checked against the truth.

Design (shares the structure of the clinical problem, not its numbers)
  steps        4-h decisions, horizon H = 18, terminal outcome +15 survive / −15 die
  actions      the same 5 × 5 grid: IV fluid bin f, vasopressor bin v, a = 5 v + f
  latent       shock severity σ ∈ [0, 1] (natural course: recovery unless hypotension persists),
               volume status vol (≤ 0 hypovolaemic, > 1 overloaded), fluid responsiveness (60 % of
               patients), vasopressor sensitivity
  physiology   MAP falls with σ; fluid raises MAP only when hypovolaemic AND responsive; vasopressors
               raise MAP; overload damages the lungs (SOFA ↑) without raising MAP; very high
               vasopressor doses cause ischaemia (lactate ↑); death hazard from hypotension, lactate,
               SOFA, overload and maximal vasopressor
  clinicians   stochastic, confounded by severity, sticky (repeat the previous dose), rarely use the
               maximal vasopressor dose, and — the known room for improvement — give more fluid to
               hypotensive patients whatever their volume status (over-resuscitation of the
               overloaded / non-responsive)
  observed     MAP, lactate, SOFA, a noisy volume proxy, heart rate, age, step, previous doses,
               cumulative fluid (fluid responsiveness and sensitivity stay hidden)
"""

import numpy as np

H = 18
FLUID_L = np.array([0.0, 0.25, 0.75, 1.5, 3.0])          # litres per 4 h, per fluid bin
VASO_NE = np.array([0.0, 0.03, 0.08, 0.15, 0.40])        # mcg/kg/min, per vasopressor bin
N_ACT = 25
FEATURES = ["map", "lactate", "sofa", "vol_proxy", "hr", "age", "step", "prev_f", "prev_v",
            "cum_fluid", "shock_index"]


class SepsisSim:

    def __init__(self, hazard_intercept=-5.6, seed=0):
        self.b0 = hazard_intercept
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ patients
    def reset(self, n):
        r = self.rng
        st = {
            "age": np.clip(r.normal(65, 14, n), 18, 95),
            "fr": r.random(n) < 0.6,                                   # fluid responsive (hidden)
            "sens": r.uniform(0.6, 1.4, n),                             # vasopressor sensitivity
            "sigma": np.clip(r.beta(2.0, 2.5, n), 0, 1),                # shock severity (hidden)
            "vol": r.normal(-0.3, 0.45, n),
            "lac": np.clip(r.lognormal(np.log(2.0), 0.5, n), 0.5, 15),
            "map": None, "sofa": None,
            "prev_f": np.zeros(n, int), "prev_v": np.zeros(n, int),
            "cum_fluid": np.zeros(n), "t": 0, "alive": np.ones(n, bool),
        }
        st["map"] = self._map(st, np.zeros(n), np.zeros(n))
        st["sofa"] = self._sofa(st, np.zeros(n))
        return st

    def _map(self, st, fluid_l, ne):
        resp = np.where(st["fr"] & (st["vol"] < 0.4), 1.0, 0.15)
        base = 82 - 34 * st["sigma"]
        return np.clip(base + 9.0 * resp * np.minimum(fluid_l, 2.0)
                       + 55 * st["sens"] * ne / (ne + 0.08) + self.rng.normal(0, 4, len(base)),
                       30, 130)

    def _sofa(self, st, ne):
        sofa = (5 * st["sigma"] + 2.5 * (st["map"] < 65) + 3.5 * np.maximum(st["vol"] - 1.0, 0)
                + 2.0 * (ne > 0.1) + 0.03 * (st["age"] - 50) + self.rng.normal(0, 0.8, len(ne)))
        return np.clip(np.round(sofa), 0, 20)

    # ------------------------------------------------------------------ observation
    def observe(self, st):
        n = len(st["age"])
        hr = np.clip(85 + 30 * st["sigma"] - 0.2 * (st["map"] - 70) + self.rng.normal(0, 6, n), 40, 180)
        x = np.stack([st["map"], st["lac"], st["sofa"],
                      st["vol"] + self.rng.normal(0, 0.25, n), hr, st["age"],
                      np.full(n, st["t"]), st["prev_f"], st["prev_v"], st["cum_fluid"],
                      hr / np.maximum(st["map"] * 1.4, 1)], axis=1)
        return x.astype(np.float32)

    # ------------------------------------------------------------------ dynamics
    def step(self, st, a):
        r = self.rng
        n = len(a)
        f, v = a % 5, a // 5
        fluid_l, ne = FLUID_L[f], VASO_NE[v]
        alive = st["alive"].copy()
        # volume: fluid in, losses and capillary leak out
        st["vol"] = st["vol"] + 0.55 * fluid_l - 0.25 - 0.15 * st["sigma"] + r.normal(0, 0.08, n)
        # shock course: recovery, worse under persistent hypotension
        st["sigma"] = np.clip(st["sigma"] - 0.07 + 0.12 * (st["map"] < 60)
                              + 0.08 * np.maximum(st["vol"] - 1.2, 0) + r.normal(0, 0.04, n), 0, 1)
        st["map"] = self._map(st, fluid_l, ne)
        st["lac"] = np.clip(0.72 * st["lac"] + 1.6 * st["sigma"] + 0.9 * (st["map"] < 60)
                            + 6.0 * np.maximum(ne - 0.15, 0) + r.normal(0, 0.25, n), 0.5, 20)
        st["sofa"] = self._sofa(st, ne)
        z = (self.b0 + 0.055 * np.maximum(68 - st["map"], 0) + 0.22 * st["lac"]
             + 0.11 * st["sofa"] + 1.1 * np.maximum(st["vol"] - 1.3, 0) + 0.7 * (v == 4)
             + 0.012 * (st["age"] - 65))
        die = alive & (r.random(n) < 1.0 / (1.0 + np.exp(-z)))
        st["alive"] = alive & ~die
        st["prev_f"], st["prev_v"] = f, v
        st["cum_fluid"] = st["cum_fluid"] + fluid_l
        st["t"] += 1
        return die


# ---------------------------------------------------------------------- clinicians
def behaviour_probs(x):
    """
    The clinicians' (behaviour) policy π_b(a | x) on observations x (n, F). Factorised fluid ×
    vasopressor softmax; confounded by severity; sticky; over-gives fluid to hypotensive patients
    regardless of the volume proxy (the room for improvement).
    """
    mapv, lac, vol, pf, pv = x[:, 0], x[:, 1], x[:, 3], x[:, 7].astype(int), x[:, 8].astype(int)
    k = np.arange(5)[None, :]
    hypo, very_hypo, high = (mapv < 65)[:, None], (mapv < 58)[:, None], (mapv > 75)[:, None]
    hilac = (lac > 2.5)[:, None]
    f_logit = (k * (0.55 * hypo + 0.35 * hilac - 0.45 * high - 0.05)
               - 0.16 * k ** 2 + 1.0 * (k == pf[:, None]) + 0.0 * vol[:, None])
    v_logit = (k * (1.0 * very_hypo + 0.45 * hypo - 0.7 * high - 0.55)
               - 0.3 * k ** 2 + 1.6 * (k == pv[:, None]))
    lf = f_logit - f_logit.max(1, keepdims=True)
    lv = v_logit - v_logit.max(1, keepdims=True)
    pf_, pv_ = np.exp(lf), np.exp(lv)
    pf_ /= pf_.sum(1, keepdims=True)
    pv_ /= pv_.sum(1, keepdims=True)
    return (pv_[:, :, None] * pf_[:, None, :]).reshape(len(x), N_ACT)     # a = 5 v + f


def heuristic_good_probs(x):
    """A hand-written better policy (for calibration only): fluid only if the volume proxy is low."""
    p = behaviour_probs(x).reshape(len(x), 5, 5)
    over = (x[:, 3] > 0.6)[:, None, None]
    p = np.where(over & (np.arange(5)[None, None, :] >= 2), p * 0.05, p)
    return (p / p.sum((1, 2), keepdims=True)).reshape(len(x), N_ACT)


# ---------------------------------------------------------------------- data and rollouts
def generate(n, policy=behaviour_probs, seed=0, hazard_intercept=-5.6):
    """
    n trajectories under `policy` (a function x -> probs). Returns the dataset dict in the pipeline's
    tensor format: S (n, H, F) observations, a, f, v, valid, length, died, sofa, lactate, map,
    and the behaviour probabilities of the logged actions' states (pib_true, (n, H, 25)).
    """
    sim = SepsisSim(hazard_intercept, seed)
    st = sim.reset(n)
    S = np.zeros((n, H, len(FEATURES)), np.float32)
    A = np.zeros((n, H), np.int64)
    P = np.zeros((n, H, N_ACT), np.float32)
    valid = np.zeros((n, H), np.float32)
    died = np.zeros(n, np.int64)
    length = np.zeros(n, np.int64)
    rng = np.random.default_rng(seed + 10_000)
    for t in range(H):
        x = sim.observe(st)
        alive = st["alive"]
        probs = policy(x)
        a = (probs.cumsum(1) > rng.random(n)[:, None]).argmax(1)
        S[alive, t], A[alive, t], valid[alive, t] = x[alive], a[alive], 1.0
        P[alive, t] = behaviour_probs(x)[alive]
        length[alive] += 1
        die = sim.step(st, a)
        died |= die
    d = {"S": S, "a": A, "f": A % 5, "v": A // 5, "valid": valid, "length": length, "died": died,
         "pib_true": P, "map": S[..., 0], "lactate": S[..., 1], "sofa": S[..., 2]}
    return d


def true_mortality(policy, n=20000, seed=123, hazard_intercept=-5.6):
    """Monte-Carlo mortality of a policy (a function x -> probs) on fresh simulated patients."""
    sim = SepsisSim(hazard_intercept, seed)
    st = sim.reset(n)
    rng = np.random.default_rng(seed + 1)
    died = np.zeros(n, bool)
    for _ in range(H):
        x = sim.observe(st)
        probs = policy(x)
        a = (probs.cumsum(1) > rng.random(n)[:, None]).argmax(1)
        died |= sim.step(st, a)
    return float(died.mean())
