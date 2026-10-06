"""
③ Clinician (behaviour) model π̂_b(a|s) (blueprint Sect. 9.3, 10.1).

MLP on the encoder state, early stopping on validation NLL, temperature
scaling (Guo et al. 2017) on validation, probability floor 1e-3.
Used ONLY for off-policy evaluation, the out-of-distribution metric and the
behaviour-cloning baseline — never to choose doses for the proposed method.
"""

import copy

import numpy as np
import torch
import torch.nn.functional as F

from .networks import N_ACTIONS, MLPClassifier


def _flat(S, d):
    v = d["valid"] > 0
    return S[v], d["a"][v]


class BehaviorModel:

    def __init__(self, in_dim, cfg, device, seed=0):
        b = cfg["behavior"]
        torch.manual_seed(seed)
        self.net = MLPClassifier(in_dim, N_ACTIONS, hidden=b["hidden"], layers=b.get("layers", 2),
                                 dropout=b.get("dropout", 0.1)).to(device)
        self.cfg, self.device, self.seed = b, device, seed
        self.temperature = 1.0

    def fit(self, S_train, d_train, S_val, d_val, log=print):
        Xtr, ytr = _flat(S_train, d_train)
        Xva, yva = _flat(S_val, d_val)
        Xtr, ytr = torch.as_tensor(Xtr, device=self.device), torch.as_tensor(ytr, device=self.device)
        Xva, yva = torch.as_tensor(Xva, device=self.device), torch.as_tensor(yva, device=self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg["lr"], weight_decay=1e-5)
        rng = np.random.default_rng(self.seed)
        best, best_state, bad = np.inf, None, 0
        for epoch in range(self.cfg["max_epochs"]):
            self.net.train()
            perm = rng.permutation(len(ytr))
            for s in range(0, len(perm), 512):
                i = torch.as_tensor(perm[s:s + 512], device=self.device)
                loss = F.cross_entropy(self.net(Xtr[i]), ytr[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                vl = F.cross_entropy(self.net(Xva), yva).item()
            if vl < best - 1e-4:
                best, best_state, bad = vl, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
            if bad >= self.cfg["patience"]:
                break
        self.net.load_state_dict(best_state)
        self.net.eval()

        # temperature scaling on validation
        with torch.no_grad():
            logits = self.net(Xva)
        t = torch.zeros(1, device=self.device, requires_grad=True)
        topt = torch.optim.LBFGS([t], lr=0.1, max_iter=100)

        def closure():
            topt.zero_grad()
            loss = F.cross_entropy(logits / t.exp(), yva)
            loss.backward()
            return loss

        topt.step(closure)
        self.temperature = float(t.exp().item())
        with torch.no_grad():
            nll = F.cross_entropy(logits / self.temperature, yva).item()
            acc = (logits.argmax(-1) == yva).float().mean().item()
        log(f"    behaviour model: val NLL {nll:.3f}, top-1 acc {acc:.3f}, "
            f"temperature {self.temperature:.2f}")
        return {"val_nll": nll, "val_acc": acc, "temperature": self.temperature}

    @torch.no_grad()
    def proba(self, S):
        """S: (..., d) -> (..., 25) calibrated probabilities with floor."""
        shape = S.shape[:-1]
        out = []
        flat = S.reshape(-1, S.shape[-1])
        for s in range(0, len(flat), 8192):
            x = torch.as_tensor(flat[s:s + 8192], device=self.device)
            out.append(torch.softmax(self.net(x) / self.temperature, -1).cpu().numpy())
        p = np.concatenate(out).reshape(*shape, N_ACTIONS)
        p = np.maximum(p, self.cfg["prob_floor"])
        return (p / p.sum(-1, keepdims=True)).astype(np.float32)

    def state_dict(self):
        return {"net": self.net.state_dict(), "temperature": self.temperature}

    def load_state_dict(self, sd):
        self.net.load_state_dict(sd["net"])
        self.temperature = sd["temperature"]
        self.net.eval()


def cross_fitted_proba(S, d, cfg, device, folds=5, seed=0, log=print):
    """
    Out-of-fold behaviour probabilities for an external dataset (eICU), whose
    clinicians differ from MIMIC's: each trajectory's probabilities come from
    a model fitted on the other folds.
    """
    n = len(d["length"])
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, folds, n)
    P = np.zeros(S.shape[:2] + (N_ACTIONS,), np.float32)
    for k in range(folds):
        tr = np.where(fold != k)[0]
        rng2 = np.random.default_rng(seed + k)
        rng2.shuffle(tr)
        n_val = max(1, len(tr) // 8)
        va, tr = tr[:n_val], tr[n_val:]
        sub = lambda idx: {key: v[idx] for key, v in d.items()}  # noqa: E731
        m = BehaviorModel(S.shape[-1], cfg, device, seed=seed + k)
        m.fit(S[tr], sub(tr), S[va], sub(va), log=lambda *_: None)
        te = np.where(fold == k)[0]
        P[te] = m.proba(S[te])
    log(f"    eICU behaviour model: {folds}-fold cross-fitted")
    return P
