"""
Preprocessing and MDP tensors (blueprint Sect. 4.1, 5).

- Split MIMIC by patient: 70 / 10 / 20 (train / val / test); eICU = external test.
- Imputation: forward fill (already done in windows.py), then KNN imputation
  fitted on training rows only.
- log(1 + x) for heavy-tailed variables, z-scoring with training statistics.
- Actions: fluid bin f and vasopressor bin v in {0..4}; bin 0 = no drug,
  bins 1-4 = quartiles of the NON-ZERO training doses; a = 5 v + f.
- Rewards:
    original (Eq. 1):  ±15 at the end  - 0.5 max(ΔSOFA, 0)
                       - 0.1 max(65 - MAP_{t+1}, 0) - 0.2 (Lac_{t+1} - Lac_t)
    shaped   (Eq. 5):  R_terminal(s') + γ Φ(s') - Φ(s),
                       Φ(s) = -(w1 SOFA + w2 Lac + w3 max(0, 65 - MAP)),  Φ(terminal) = 0
    terminal-only:     ±15 at the end (used for all off-policy evaluation, Sect. 10.1)
"""

import numpy as np
import pandas as pd

from .common import FEATURES, LOG_TRANSFORM, MEASURED

KNN_FIT_ROWS = 20000          # KNN reference set size (keeps full MIMIC-IV tractable)
KNN_NEIGHBOURS = 10


# ------------------------------------------------------------
# Patient-level split
# ------------------------------------------------------------

def split_patients(df, cfg, seed=0):
    patients = np.array(sorted(df["patient_id"].unique(), key=str))
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    s = cfg["split"]
    n_train = int(round(s["train"] * len(patients)))
    n_val = int(round(s["val"] * len(patients)))
    assign = {}
    for p in patients[:n_train]:
        assign[p] = "train"
    for p in patients[n_train:n_train + n_val]:
        assign[p] = "val"
    for p in patients[n_train + n_val:]:
        assign[p] = "test"
    return df["patient_id"].map(assign)


# ------------------------------------------------------------
# Imputation + scaling (fitted on training rows)
# ------------------------------------------------------------

class KNNImputerGPU:
    """
    Exact re-implementation of sklearn's KNNImputer (uniform weights, nan-Euclidean distance)
    on the GPU: for every missing value, the mean of the k nearest reference rows that HAVE
    that feature. nan-Euclidean: d² = (F / #common) · Σ_common (x − y)²  (sklearn's definition).
    """

    def __init__(self, k=KNN_NEIGHBOURS):
        self.k = k

    def fit(self, X):
        self.ref = np.asarray(X, np.float32)
        self.ref_mask = ~np.isnan(self.ref)
        self.col_mean = np.where(self.ref_mask.any(0), np.nanmean(
            np.where(self.ref_mask, self.ref, np.nan), axis=0), 0.0).astype(np.float32)
        return self

    def transform(self, X, batch=2048):
        import torch
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        X = np.asarray(X, np.float32)
        out = X.copy()
        F = X.shape[1]
        ref = torch.as_tensor(np.nan_to_num(self.ref), device=dev)
        rm = torch.as_tensor(self.ref_mask, dtype=torch.float32, device=dev)
        ref_sq = (ref * ref * rm)
        ref_v = ref * rm
        k = min(self.k, len(ref))
        for s in range(0, len(X), batch):
            chunk = X[s:s + batch]
            miss = np.isnan(chunk)
            if not miss.any():
                continue
            q = torch.as_tensor(np.nan_to_num(chunk), device=dev)
            qm = torch.as_tensor(~miss, dtype=torch.float32, device=dev)
            common = qm @ rm.T
            sq = (q * q * qm) @ rm.T + qm @ ref_sq.T - 2 * (q * qm) @ ref_v.T
            d = sq.clamp(min=0) * (F / common.clamp(min=1))
            d = torch.where(common > 0, d, torch.full_like(d, float("inf")))
            for j in np.where(miss.any(0))[0]:
                rows = torch.as_tensor(np.where(miss[:, j])[0], device=dev)
                dj = d[rows]
                dj = torch.where(rm[:, j][None, :] > 0, dj, torch.full_like(dj, float("inf")))
                dist, idx = dj.topk(k, dim=1, largest=False)
                ok = torch.isfinite(dist).float()
                vals = (ref[idx, j] * ok).sum(1) / ok.sum(1).clamp(min=1)
                vals = torch.where(ok.sum(1) > 0, vals, torch.full_like(vals, float(self.col_mean[j])))
                out[s + rows.cpu().numpy(), j] = vals.cpu().numpy()
        return out


class Preprocessor:

    @staticmethod
    def _features(df):
        """Feature matrix with ±inf treated as missing (one inf would poison the means)."""
        X = df[FEATURES].to_numpy(dtype=float, copy=True)      # writable (pandas copy-on-write)
        X[~np.isfinite(X)] = np.nan
        return X

    def fit(self, train):
        X = self._features(train)
        rng = np.random.default_rng(0)
        idx = rng.choice(len(X), size=min(len(X), KNN_FIT_ROWS), replace=False)

        # standardise for KNN distances, impute, then un-standardise
        self.knn_mu = np.nanmean(X, axis=0)
        self.knn_sd = np.nanstd(X, axis=0)
        self.knn_mu = np.where(np.isnan(self.knn_mu), 0.0, self.knn_mu)
        self.knn_sd = np.where(~(self.knn_sd > 0), 1.0, self.knn_sd)
        self.imputer = KNNImputerGPU(KNN_NEIGHBOURS).fit((X[idx] - self.knn_mu) / self.knn_sd)

        imputed = self.impute(train)
        Z = self._log(imputed)
        self.mu = Z.mean(axis=0)
        self.sd = Z.std(axis=0)
        self.sd[self.sd < 1e-6] = 1.0
        return self

    def impute(self, df):
        X = self._features(df)
        Z = self.imputer.transform((X - self.knn_mu) / self.knn_sd)
        return Z.astype(float) * self.knn_sd + self.knn_mu

    @staticmethod
    def _log(X):
        X = X.copy()
        for j, f in enumerate(FEATURES):
            if f in LOG_TRANSFORM:
                X[:, j] = np.log1p(np.clip(X[:, j], 0, None))
        return X

    def scale(self, imputed):
        return ((self._log(imputed) - self.mu) / self.sd).astype(np.float32)


# ------------------------------------------------------------
# Action bins
# ------------------------------------------------------------

def fit_bins(train, n_bins):
    """Quartile edges of the non-zero training doses (bins 1..n_bins-1)."""
    qs = np.linspace(0, 1, n_bins)[1:-1]
    edges = {}
    for col in ["fluid_ml", "vaso"]:
        nz = train.loc[train[col] > 0, col]
        edges[col] = np.quantile(nz, qs) if len(nz) else np.zeros(len(qs))
    return edges


def to_bins(values, edges):
    values = np.asarray(values, dtype=float)
    return np.where(values > 0, 1 + np.searchsorted(edges, values, side="right"), 0).astype(int)


# ------------------------------------------------------------
# Rewards
# ------------------------------------------------------------

def potential(sofa, lactate, map_, r):
    return -(r["w_sofa"] * sofa + r["w_lactate"] * lactate
             + r["w_map"] * np.maximum(0.0, r["map_target"] - map_))


def rewards(sofa, lactate, map_, died, T, cfg):
    """
    Per-trajectory reward vectors of length T for transitions t -> t+1;
    the last transition ends the episode and carries the ±15 outcome.
    """
    r = cfg["reward"]
    gamma = cfg["gamma"]
    terminal = np.zeros(T)
    terminal[-1] = -r["terminal"] if died else r["terminal"]

    original = terminal.copy()
    shaped = terminal.copy()
    phi = potential(sofa, lactate, map_, r)
    for t in range(T - 1):
        original[t] += (-r["w_sofa"] * max(sofa[t + 1] - sofa[t], 0.0)
                        - r["w_map"] * max(r["map_target"] - map_[t + 1], 0.0)
                        - r["w_lactate"] * (lactate[t + 1] - lactate[t]))
        shaped[t] += gamma * phi[t + 1] - phi[t]
    shaped[-1] += 0.0 - phi[-1]                     # Φ(terminal) = 0
    return terminal, original, shaped


# ------------------------------------------------------------
# Padded trajectory tensors
# ------------------------------------------------------------

def to_tensors(df, scaled, imputed, cfg, max_T):
    """
    Returns a dict of arrays, one row per trajectory (padded to max_T):
      X (N,T,47) scaled state, R (N,T,47) imputed raw values (audits, concordance),
      M/TAU (N,T,47) measurement masks / hours since measured,
      PREV (N,T,10) one-hot fluid / vasopressor bins of the preceding 4 h (encoder history),
      a, f, v (N,T) actions, r_terminal / r_original / r_shaped (N,T),
      valid (N,T) step mask, length (N,), died (N,), sofa/lactate/map raw (N,T)
    """
    feat_idx = {f: j for j, f in enumerate(FEATURES)}
    meas_idx = [feat_idx[v] for v in MEASURED]

    df = df.reset_index(drop=True)
    groups = df.groupby("stay_id", sort=True).indices
    N, F = len(groups), len(FEATURES)

    out = {
        "X": np.zeros((N, max_T, F), np.float32),
        "R": np.zeros((N, max_T, F), np.float32),
        "PREV": np.zeros((N, max_T, 10), np.float32),
        "hospital_id": np.zeros(N, np.int64),
        "M": np.ones((N, max_T, F), np.float32),
        "TAU": np.zeros((N, max_T, F), np.float32),
        "a": np.zeros((N, max_T), np.int64),
        "f": np.zeros((N, max_T), np.int64),
        "v": np.zeros((N, max_T), np.int64),
        "valid": np.zeros((N, max_T), np.float32),
        "length": np.zeros(N, np.int64),
        "died": np.zeros(N, np.int64),
        "stay_id": np.zeros(N, np.int64),
    }
    for k in ["r_terminal", "r_original", "r_shaped", "sofa", "lactate", "map",
              "fluid_ml", "vaso", "vaso_prev"]:
        out[k] = np.zeros((N, max_T), np.float32)
    out["baseline"] = np.zeros((N, 5), np.float32)          # for discordance analysis

    for i, (stay, rows) in enumerate(groups.items()):
        rows = np.sort(rows)[:max_T]
        T = len(rows)
        sub = df.iloc[rows]
        imp = imputed[rows]
        sofa = imp[:, feat_idx["sofa"]]
        lac = imp[:, feat_idx["lactate"]]
        mp = imp[:, feat_idx["map"]]
        died = int(sub["died"].iloc[0])

        out["X"][i, :T] = scaled[rows]
        out["R"][i, :T] = imp
        out["PREV"][i, np.arange(T), sub["f_prev"].to_numpy()] = 1.0
        out["PREV"][i, np.arange(T), 5 + sub["v_prev"].to_numpy()] = 1.0
        out["vaso_prev"][i, :T] = sub["vaso_prev"].to_numpy()
        out["hospital_id"][i] = int(sub["hospital_id"].iloc[0])
        m = np.ones((T, F), np.float32)
        tau = np.zeros((T, F), np.float32)
        m[:, meas_idx] = sub[[f"m_{v}" for v in MEASURED]].to_numpy()
        tau[:, meas_idx] = sub[[f"tau_{v}" for v in MEASURED]].to_numpy() / 72.0
        out["M"][i, :T] = m
        out["TAU"][i, :T] = tau
        out["f"][i, :T] = sub["f"].to_numpy()
        out["v"][i, :T] = sub["v"].to_numpy()
        out["a"][i, :T] = 5 * out["v"][i, :T] + out["f"][i, :T]
        out["fluid_ml"][i, :T] = sub["fluid_ml"].to_numpy()
        out["vaso"][i, :T] = sub["vaso"].to_numpy()
        out["valid"][i, :T] = 1.0
        out["length"][i] = T
        out["died"][i] = died
        out["stay_id"][i] = stay
        out["sofa"][i, :T], out["lactate"][i, :T], out["map"][i, :T] = sofa, lac, mp
        term, orig, shaped = rewards(sofa, lac, mp, died, T, cfg)
        out["r_terminal"][i, :T], out["r_original"][i, :T], out["r_shaped"][i, :T] = term, orig, shaped
        out["baseline"][i] = [sofa[0], lac[0], imp[0, feat_idx["age"]],
                              imp[0, feat_idx["charlson"]], imp[0, feat_idx["mechvent"]]]
    return out
