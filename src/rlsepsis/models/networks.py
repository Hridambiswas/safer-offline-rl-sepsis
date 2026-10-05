"""
Network building blocks (blueprint Sect. 9.3).

ResidualMLP : the specification's MLP, 3 hidden layers of 256 units, ReLU,
              residual connections, optional LayerNorm.
QNet heads  : "plain"     25 outputs (replication spec)
              "dueling"   V + (A - mean A)                     (Raghu et al. 2017)
              "factored"  V + A_fluid(f) + A_vaso(v) [+ A_int(f, v)]  (Eq. 17, Tang et al. 2022)
QEnsemble   : M independent QNets (Sect. 9.3 ②)
"""

import torch
import torch.nn as nn

N_BINS = 5
N_ACTIONS = N_BINS * N_BINS


def action_fv(a):
    """a = 5 v + f  ->  (f, v)"""
    return a % N_BINS, a // N_BINS


class ResidualMLP(nn.Module):

    def __init__(self, in_dim, hidden=256, layers=3, layernorm=True):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList()
        for _ in range(layers - 1):
            self.blocks.append(nn.Sequential(
                nn.LayerNorm(hidden) if layernorm else nn.Identity(),
                nn.Linear(hidden, hidden), nn.ReLU()))
        self.out_norm = nn.LayerNorm(hidden) if layernorm else nn.Identity()
        self.out_dim = hidden

    def forward(self, x):
        h = torch.relu(self.inp(x))
        for block in self.blocks:
            h = h + block(h)
        return self.out_norm(h)


class QNet(nn.Module):

    def __init__(self, in_dim, head="factored", hidden=256, layers=3, layernorm=True,
                 interaction=True):
        super().__init__()
        self.head = head
        self.interaction = interaction
        self.body = ResidualMLP(in_dim, hidden, layers, layernorm)
        h = self.body.out_dim
        if head == "plain":
            self.q = nn.Linear(h, N_ACTIONS)
        elif head == "dueling":
            self.v = nn.Linear(h, 1)
            self.adv = nn.Linear(h, N_ACTIONS)
        elif head == "factored":
            self.v = nn.Linear(h, 1)
            self.a_fluid = nn.Linear(h, N_BINS)
            self.a_vaso = nn.Linear(h, N_BINS)
            self.a_int = nn.Linear(h, N_ACTIONS) if interaction else None
        else:
            raise ValueError(head)

    def forward(self, x):
        z = self.body(x)
        if self.head == "plain":
            return self.q(z)
        if self.head == "dueling":
            adv = self.adv(z)
            return self.v(z) + adv - adv.mean(-1, keepdim=True)
        af = self.a_fluid(z)
        av = self.a_vaso(z)
        af = af - af.mean(-1, keepdim=True)
        av = av - av.mean(-1, keepdim=True)
        # q[v, f] laid out as a = 5 v + f
        q = self.v(z).unsqueeze(-1) + av.unsqueeze(-1) + af.unsqueeze(-2)
        q = q.flatten(-2)
        if self.a_int is not None:
            ai = self.a_int(z)
            q = q + ai - ai.mean(-1, keepdim=True)
        return q

    def interaction_l2(self):
        if self.head == "factored" and self.a_int is not None:
            return (self.a_int.weight ** 2).sum()
        return torch.zeros((), device=next(self.parameters()).device)


class QEnsemble(nn.Module):

    def __init__(self, n, in_dim, **kw):
        super().__init__()
        self.members = nn.ModuleList([QNet(in_dim, **kw) for _ in range(n)])

    def forward(self, x):
        """(M, B, 25)"""
        return torch.stack([m(x) for m in self.members])


class MLPClassifier(nn.Module):

    def __init__(self, in_dim, n_out, hidden=128, layers=2, dropout=0.1):
        super().__init__()
        mods, d = [], in_dim
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        mods.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)
