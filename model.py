import math

import torch
import torch.nn as nn

D = 32
NTAB = 30


class SparseTopoAttention(nn.Module):
    def __init__(self, d=D, heads=4, topk=8, dropout=0.1):
        super().__init__()
        self.h = heads
        self.topk = topk
        self.dk = d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.topo = nn.Parameter(torch.randn(NTAB, NTAB) * 0.02)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, N, _ = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.dk)
        att = att + self.topo.unsqueeze(0).unsqueeze(0)
        topi = att.topk(self.topk, dim=-1).indices
        keep = torch.zeros_like(att).scatter(-1, topi, 1.0)
        att = att.masked_fill(keep == 0, float("-inf")).softmax(-1)
        att = torch.nan_to_num(att, nan=0.0)
        out = (self.drop(att) @ v).transpose(1, 2).reshape(B, N, -1)
        return self.out(out)


class SelectiveSSM(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.proj = nn.Linear(d, 3 * d)

    def forward(self, x):
        a, b, c = self.proj(x).chunk(3, dim=-1)
        a = torch.sigmoid(a)
        h = torch.zeros(x.size(0), x.size(2), device=x.device)
        ys = []
        for t in range(x.size(1)):
            h = a[:, t] * h + b[:, t]
            ys.append(c[:, t] * h)
        return torch.stack(ys, dim=1)


class ResMamba(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.ssm = SelectiveSSM(d)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        return x + self.proj(self.ssm(self.norm(x)))


class OSTRANet(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        rng_state = torch.get_rng_state()
        self.val_w = nn.Parameter(torch.randn(NTAB, D) * 0.02)
        self.id_emb = nn.Parameter(torch.randn(NTAB, D) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.tab_attn1 = SparseTopoAttention(D, 4, topk=8)
        self.tab_norm1 = nn.LayerNorm(D)
        self.tab_attn2 = SparseTopoAttention(D, 4, topk=8)
        self.tab_norm2 = nn.LayerNorm(D)
        self.traj_in = nn.Linear(2, D)
        self.register_buffer("dt", torch.tensor([3.0, 2.0, 1.0, 0.0]))
        self.gamma = nn.Parameter(torch.tensor(0.3))
        self.traj_ssm = ResMamba(D)
        self.cross_mamba = ResMamba(D)
        self.pheno_enc = nn.Sequential(nn.Linear(4, 8), nn.ReLU())
        self.modal_w = nn.Linear(D + D + D + 8, 4)
        self.head = nn.Sequential(
            nn.Linear(4 * D, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 1)
        )
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(rng_state)
            self.raw_head = nn.Sequential(
                nn.Linear(38, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1),
            )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, clinical26_z, pheno, seq_z, seq_mask):
        B = clinical26_z.size(0)
        tab_in = torch.cat([clinical26_z, pheno], dim=1)
        tok = tab_in.unsqueeze(-1) * self.val_w.unsqueeze(0) + self.id_emb.unsqueeze(0)
        tok = torch.cat([self.cls.expand(B, -1, -1), tok], dim=1)
        tokc = tok[:, 1:, :]
        t = self.tab_norm1(tokc + self.tab_attn1(tokc))
        t = self.tab_norm2(t + self.tab_attn2(t))
        tab = t.mean(1) + tok[:, 0]
        rel = seq_mask * torch.exp(-torch.nn.functional.softplus(self.gamma) * self.dt).view(
            1, 4, 1
        )
        traj_in = torch.cat([seq_z * rel, seq_mask], dim=2)
        traj = self.traj_ssm(self.traj_in(traj_in)).mean(1)
        ph = self.pheno_enc(pheno)
        pair = torch.stack([tab, traj], dim=1)
        cross = self.cross_mamba(pair).mean(1)
        w = torch.softmax(self.modal_w(torch.cat([tab, traj, cross, ph], dim=1)), dim=1)
        fused = torch.cat(
            [tab * w[:, 0:1], traj * w[:, 1:2], cross * w[:, 2:3], tab * w[:, 3:4]], dim=1
        )
        structured = self.head(fused).squeeze(1)
        raw = torch.cat([clinical26_z, pheno, seq_z.flatten(1), seq_mask.flatten(1)], 1)
        direct = self.raw_head(raw).squeeze(1)
        return direct + 0.1 * structured
