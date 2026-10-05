"""
① GRU history encoder (blueprint Sect. 9.3, Eq. 16).

Input  x_t = [features_t, m_t, τ_t, a_{t-1}]   (47 scaled features, measured mask, time since
       measured, one-hot fluid / vasopressor bins of the preceding 4 h — a POMDP history
       contains past actions)
State  z_t = GRU(x_t, z_{t-1}) ∈ R^64

Pre-training loss
  L_enc = || x̂_{t+1} - x_{t+1} ||²_{m_{t+1}}      next-observation prediction on measured entries
        + η1 BCE(p̂_death(z_t), died)
        - η2 corr(g(z_t), SOFA_t)                   acuity alignment (Gao 2025)
Early stopping on validation loss; the encoder is then frozen.
"""

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GRUEncoder(nn.Module):

    N_PREV = 10

    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.gru = nn.GRU(3 * n_features + self.N_PREV, hidden, batch_first=True)
        self.next_obs = nn.Linear(hidden, n_features)
        self.death = nn.Linear(hidden, 1)
        self.sofa = nn.Linear(hidden, 1)
        self.hidden = hidden

    def forward(self, X, M, TAU, PREV):
        z, _ = self.gru(torch.cat([X, M, TAU, PREV], dim=-1))
        return z


def _loss(model, batch, cfg):
    X, M, TAU, PREV, valid, died, sofa = batch
    z = model(X, M, TAU, PREV)

    # next-observation prediction on measured entries of step t+1
    pred = model.next_obs(z[:, :-1])
    nxt_valid = (valid[:, 1:] > 0).unsqueeze(-1)
    m = M[:, 1:] * nxt_valid
    recon = ((pred - X[:, 1:]) ** 2 * m).sum() / m.sum().clamp(min=1)

    # mortality from every valid step
    logit = model.death(z).squeeze(-1)
    v = valid > 0
    bce = F.binary_cross_entropy_with_logits(
        logit[v], died.unsqueeze(1).expand_as(logit)[v].float())

    # acuity alignment: Pearson correlation of g(z_t) with SOFA_t
    g = model.sofa(z).squeeze(-1)[v]
    s = sofa[v]
    corr = ((g - g.mean()) * (s - s.mean())).mean() / (g.std() * s.std() + 1e-6)

    e = cfg["encoder"]
    return recon + e["eta_death"] * bce - e["eta_sofa"] * corr, (recon, bce, corr)


def pretrain(train, val, cfg, device, seed=0, log=print):
    e = cfg["encoder"]
    torch.manual_seed(seed)
    n_features = train["X"].shape[-1]
    model = GRUEncoder(n_features, e["hidden"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=e["lr"])

    def batches(d, shuffle, rng):
        idx = rng.permutation(len(d["length"])) if shuffle else np.arange(len(d["length"]))
        for s in range(0, len(idx), e["batch_size"]):
            b = idx[s:s + e["batch_size"]]
            yield [torch.as_tensor(d[k][b], device=device)
                   for k in ("X", "M", "TAU", "PREV", "valid")] + [
                torch.as_tensor(d["died"][b], device=device),
                torch.as_tensor(d["sofa"][b], device=device)]

    rng = np.random.default_rng(seed)
    best, best_state, bad, history = np.inf, None, 0, []
    for epoch in range(e["max_epochs"]):
        model.train()
        for batch in batches(train, True, rng):
            loss, _ = _loss(model, batch, cfg)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            parts = [(_loss(model, b, cfg), len(b[0])) for b in batches(val, False, rng)]
        n = sum(k for _, k in parts)
        vloss = sum(l.item() * k for (l, _), k in parts) / n
        recon = sum(t[0].item() * k for (_, t), k in parts) / n
        bce = sum(t[1].item() * k for (_, t), k in parts) / n
        corr = sum(t[2].item() * k for (_, t), k in parts) / n
        history.append({"epoch": epoch + 1, "val_loss": vloss, "val_recon": recon,
                        "val_bce": bce, "val_sofa_corr": corr})
        if vloss < best - 1e-4:
            best, best_state, bad = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if (epoch + 1) % 5 == 0 or bad == 0:
            log(f"    epoch {epoch + 1:3d}  val loss {vloss:.4f}  recon {recon:.4f}  "
                f"bce {bce:.4f}  sofa corr {corr:.3f}{'  *' if bad == 0 else ''}")
        if bad >= e["patience"]:
            break

    if best_state is None:
        raise RuntimeError("encoder validation loss was never finite — check the s04 tensors "
                           "for NaN/inf inputs")
    model.load_state_dict(best_state)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, history


@torch.no_grad()
def encode(model, d, device, batch=512):
    out = []
    for s in range(0, len(d["length"]), batch):
        X, M, TAU, PREV = (torch.as_tensor(d[k][s:s + batch], device=device)
                           for k in ("X", "M", "TAU", "PREV"))
        out.append(model(X, M, TAU, PREV).cpu().numpy())
    return np.concatenate(out).astype(np.float32)
