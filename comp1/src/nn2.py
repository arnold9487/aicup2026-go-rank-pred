"""整盤棋序列 Transformer 風格嵌入。"""
import numpy as np
import torch
import torch.nn as tnn
import torch.nn.functional as F
from seqfeat import P


class SeqStyle(tnn.Module):
    def __init__(self, d=256, layers=6, heads=8, T=256, dim=256, drop=0.1):
        super().__init__()
        self.pos = tnn.Embedding(363, d)          # 0..360, 361 pass, 362 pad
        self.turn = tnn.Embedding(T, d)
        self.mine = tnn.Embedding(2, d)
        self.colr = tnn.Embedding(2, d)           # 目標玩家執色
        self.cap = tnn.Embedding(4, d)
        self.lib = tnn.Embedding(4, d)
        self.hd = tnn.Embedding(10, d)
        self.patch = tnn.Embedding(9, 32)
        self.patch_proj = tnn.Sequential(tnn.Linear(P * 32, d), tnn.GELU(), tnn.Linear(d, d))
        self.cls = tnn.Parameter(torch.zeros(1, 1, d))
        layer = tnn.TransformerEncoderLayer(d, heads, 4 * d, drop, activation="gelu", batch_first=True, norm_first=True)
        self.enc = tnn.TransformerEncoder(layer, layers)
        self.norm = tnn.LayerNorm(d)
        self.att = tnn.Linear(d, 1)
        self.out = tnn.Linear(3 * d, dim)

    def forward(self, pos, patch, cap, lib, mine, hd, col):
        B, T = pos.shape
        pad = pos < 0
        p = torch.where(pad, torch.full_like(pos, 362), pos)
        x = (self.pos(p) + self.turn.weight[:T] + self.mine(mine) + self.colr(col)[:, None]
             + self.cap(cap) + self.lib(lib) + self.hd(hd.clamp(max=9))[:, None]
             + self.patch_proj(self.patch(patch).flatten(2)))
        x = torch.cat([self.cls.expand(B, -1, -1), x], 1)
        kpm = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pos.device), pad], 1)
        h = self.norm(self.enc(x, src_key_padding_mask=kpm))
        cls, h = h[:, 0], h[:, 1:]
        m = (mine.bool() & ~pad).unsqueeze(-1)
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        a = self.att(h).squeeze(-1).float().masked_fill(~m.squeeze(-1), -1e4)
        att = (torch.softmax(a, 1).to(h.dtype).unsqueeze(-1) * h).sum(1)
        return self.out(torch.cat([cls, mean, att], 1))


def to_dev(b, dev="cuda"):
    pos, patch, cap, lib, mine, hd, col = b
    t = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a)).to(dev, non_blocking=True).to(dt)
    return (t(pos, torch.long), t(patch, torch.long), t(cap, torch.long), t(lib, torch.long),
            t(mine, torch.long), t(hd, torch.long), t(col, torch.long))


@torch.no_grad()
def embed2(model, sampler, gidx, bs=256, dev="cuda"):
    model.eval()
    outs = []
    for a in range(0, len(gidx), bs):
        b = to_dev(sampler.batch(gidx[a:a + bs]), dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = model(*b)
        outs.append(F.normalize(e.float()).cpu().numpy())
    model.train()
    return np.concatenate(outs)
