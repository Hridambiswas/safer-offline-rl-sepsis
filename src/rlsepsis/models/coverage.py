"""
Data coverage n̂(s): how many training states lie close to s in the frozen encoder space
(blueprint Sect. 6, density estimator).

n̂(s) = number of training reference states within radius R of s, where R is the median
distance to the k-th nearest neighbour. Combined with the clinician model,
n̂(s, a) ≈ n̂(s) · π̂_b(a | s) estimates how often dose a was given in states like s.

Leave-own-stay-out: consecutive 4-h states of one stay lie close together in the encoder
space, so a training state would otherwise be "covered" by its own trajectory, which a
held-out (val / test / eICU) state never is. When `groups` (stay index per row) is given,
neighbours from the same stay are ignored, both for R and for the training counts, so n̂
measures evidence from OTHER patients on every split and train quantiles transfer.

Used by: Contribution B (α(s)), Contribution D (deferral), the SPIBB baseline, the audits.
"""

import numpy as np
import torch


class Coverage:

    def __init__(self, k=20, max_ref=50000, seed=0):
        self.k, self.max_ref, self.seed = k, max_ref, seed

    @torch.no_grad()
    def fit(self, S_train, device, groups=None):
        """S_train (n, D); groups (n,) stay index of every row (leave-own-stay-out), optional."""
        rng = np.random.default_rng(self.seed)
        ref = S_train
        g = np.full(len(ref), -1, np.int64) if groups is None else np.asarray(groups, np.int64)
        if len(ref) > self.max_ref:
            pick = rng.choice(len(ref), self.max_ref, replace=False)
            ref, g = ref[pick], g[pick]
        self.ref = np.asarray(ref, np.float32)
        self.ref_groups = g
        r = torch.as_tensor(self.ref, device=device)
        pick = torch.as_tensor(rng.choice(len(r), min(2000, len(r)), replace=False), device=device)
        dist = torch.cdist(r[pick], r)
        if groups is None:
            kth = dist.topk(min(self.k + 1, len(r)), largest=False).values[:, -1]   # skip self
        else:
            rg = torch.as_tensor(g, device=device)
            dist = dist.masked_fill(rg[None, :] == rg[pick][:, None], float("inf"))
            kth = dist.topk(min(self.k, len(r)), largest=False).values[:, -1]
            kth = kth[torch.isfinite(kth)]
        self.R = float(kth.median().item())
        return self

    @torch.no_grad()
    def counts(self, S, device, groups=None, batch=1024):
        """
        n̂ for every row of S (..., D) -> (...,), at least 1.
        groups (...,): stay index of every row of a TRAINING split -> own-stay neighbours ignored.
        """
        shape = S.shape[:-1]
        flat = np.asarray(S, np.float32).reshape(-1, S.shape[-1])
        g = None if groups is None else np.asarray(groups, np.int64).reshape(-1)
        ref = torch.as_tensor(self.ref, device=device)
        rg = torch.as_tensor(self.ref_groups, device=device) if g is not None else None
        out = []
        for s in range(0, len(flat), batch):
            q = torch.as_tensor(flat[s:s + batch], device=device)
            near = torch.cdist(q, ref) <= self.R
            if g is not None:
                near &= rg[None, :] != torch.as_tensor(g[s:s + batch], device=device)[:, None]
            out.append(near.sum(1).float().cpu().numpy())
        return np.maximum(np.concatenate(out), 1.0).reshape(shape)

    def state_dict(self):
        return {"ref": self.ref, "R": self.R, "k": self.k, "ref_groups": self.ref_groups}

    def load_state_dict(self, sd):
        self.ref, self.R, self.k = sd["ref"], float(sd["R"]), int(sd["k"])
        self.ref_groups = sd.get("ref_groups", np.full(len(self.ref), -1, np.int64))
        return self
