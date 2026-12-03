"""第一版模型：讀單盤落子序列的 Transformer，輸出該玩家的 10 級棋力機率。

整題預測 = 各盤 log 機率相加後做期望得分決策（見 common.py）。
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (K, WORK, decide, eval_questions, load_data, make_questions,
                    split_players, aggregate, RANKS)

MAXLEN = 400
NCOORD = 362


def symmetry_table():
    tabs = []
    ys, xs = np.divmod(np.arange(361), 19)
    for k in range(8):
        y, x = ys.copy(), xs.copy()
        if k & 4:
            y, x = x, y
        if k & 1:
            x = 18 - x
        if k & 2:
            y = 18 - y
        tabs.append(np.concatenate([y * 19 + x, [361]]))
    return torch.tensor(np.stack(tabs), dtype=torch.long)


class Block(nn.Module):
    def __init__(self, d, h, ff, drop):
        super().__init__()
        self.h = h
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, t, d)))
        return x + self.drop(self.ff(self.ln2(x)))


CAPT_EDGES = np.array([1, 2, 3, 6])            # 提子數 0 / 1 / 2 / 3-5 / 6+
LIFE_EDGES = np.array([3, 6, 11, 21, 51])        # 存活手數 1-2 / 3-5 / 6-10 / 11-20 / 21-50 / 51+
N_EXTRA = (len(CAPT_EDGES) + 1) * (len(LIFE_EDGES) + 2)


def extra_tokens(moves_len, offsets, removed_at, n_capt):
    """把吃子資訊壓成每手一個 0..N_EXTRA-1 的代碼。"""
    t_in_game = np.arange(moves_len) - np.repeat(offsets[:-1], np.diff(offsets))
    life = np.where(removed_at < 0, 0,
                    1 + np.searchsorted(LIFE_EDGES, removed_at - t_in_game, side="right"))
    capt = np.searchsorted(CAPT_EDGES, n_capt, side="right")
    return (life * (len(CAPT_EDGES) + 1) + capt).astype(np.uint8)


class SeqModel(nn.Module):
    def __init__(self, d=256, layers=8, heads=8, drop=0.1, extra=False):
        super().__init__()
        self.extra = nn.Embedding(N_EXTRA, d) if extra else None
        self.coord = nn.Embedding(NCOORD, d)
        self.kind = nn.Embedding(4, d)      # 落子者顏色 + 是否為目標玩家
        self.pos = nn.Embedding(MAXLEN + 1, d)
        self.cls = nn.Parameter(torch.zeros(d))
        self.hd = nn.Embedding(2, d)
        self.pcol = nn.Embedding(2, d)
        self.blocks = nn.ModuleList([Block(d, heads, 4 * d, drop) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, K)

    def forward(self, coord, kind, valid, hd, pcol, extra=None):
        b, t = coord.shape
        pos = torch.arange(1, t + 1, device=coord.device)
        x = self.coord(coord) + self.kind(kind) + self.pos(pos)[None]
        if self.extra is not None:
            x = x + self.extra(extra)
        c = (self.cls + self.hd(hd) + self.pcol(pcol))[:, None]
        x = torch.cat([c, x], 1)
        keep = torch.cat([torch.ones(b, 1, dtype=torch.bool, device=coord.device), valid], 1)
        mask = keep[:, None, None, :]
        for blk in self.blocks:
            x = blk(x, mask)
        x = self.ln(x)
        # CLS 與有效 token 的平均一起用
        mean = (x[:, 1:] * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        return self.head(x[:, 0] + mean)


class Batcher:
    def __init__(self, data, device, extra=None):
        self.moves = torch.tensor(data["moves"].astype(np.int16), device=device)
        self.extra = None if extra is None else torch.tensor(extra, device=device)
        off = data["offsets"]
        self.start = torch.tensor(off[:-1], device=device)
        self.len = torch.tensor(np.minimum(np.diff(off), MAXLEN), device=device)
        self.hd = torch.tensor(np.minimum(data["hd"], 1).astype(np.int64), device=device)
        self.pcol = torch.tensor(data["color"].astype(np.int64), device=device)
        self.sym = symmetry_table().to(device)
        self.device = device

    def make(self, g, sym):
        g = torch.as_tensor(g, device=self.device)
        L = int(self.len[g].max())
        ar = torch.arange(L, device=self.device)
        valid = ar[None] < self.len[g][:, None]
        idx = torch.where(valid, self.start[g][:, None] + ar[None], 0)
        tok = self.moves[idx].long()
        coord = self.sym[torch.as_tensor(sym, device=self.device)[:, None], tok & 511]
        white = (tok >> 9) & 1
        target = (white == self.pcol[g][:, None]).long()
        kind = white + 2 * target
        coord = torch.where(valid, coord, 0)
        if self.extra is None:
            return coord, kind, valid, self.hd[g], self.pcol[g]
        return coord, kind, valid, self.hd[g], self.pcol[g], self.extra[idx].long()


def load_extra(data):
    """回傳 (訓練集 extra 代碼, 測試集 extra 代碼)。"""
    c = np.load(os.path.join(WORK, "captures.npz"))
    tr = extra_tokens(len(data["moves"]), data["offsets"], c["removed_at"], c["n_capt"])
    te = extra_tokens(len(data["t_moves"]), data["t_offsets"], c["t_removed_at"], c["t_n_capt"])
    return tr, te


@torch.no_grad()
def predict(model, batcher, games, bs=512, tta=1):
    model.eval()
    out = np.zeros((len(games), K), np.float32)
    order = np.argsort(batcher.len[torch.as_tensor(games, device=batcher.device)].cpu().numpy())
    for i in range(0, len(games), bs):
        sel = order[i:i + bs]
        g = games[sel]
        acc = 0
        for s in range(tta):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(*batcher.make(g, np.full(len(g), s)))
            acc = acc + F.log_softmax(lg.float(), -1)
        out[sel] = (acc / tta).cpu().numpy()
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="seq_v1")
    ap.add_argument("--steps", type=int, default=30000)
    # 批次 256 會超過 12GB 顯存，Windows 會溢出到系統記憶體導致慢 10 倍
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--eval_every", type=int, default=5000)
    ap.add_argument("--full", action="store_true", help="用全部玩家訓練（不留驗證）")
    ap.add_argument("--capt", action="store_true", help="加入吃子特徵（需先跑 captures.py）")
    args = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda"
    out_dir = os.path.join(WORK, args.name)
    os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, "log.txt"), "a", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + "\n"); log.flush()

    P("args", vars(args))
    data = load_data()
    rank, player, color, hd = data["rank"], data["player"], data["color"], data["hd"]
    is_val = split_players(rank, player)
    usable = hd <= 1
    if args.full:
        is_val[:] = False
    tr = np.flatnonzero(usable & ~is_val)
    va = np.flatnonzero(usable & is_val)
    P(f"train games {len(tr)}, val games {len(va)}")

    # 抽樣權重：每位玩家的盤數開根號反比，再讓每個等級總權重相同
    n_p = np.bincount(player[tr], minlength=player.max() + 1)
    w = 1.0 / np.sqrt(n_p[player[tr]])
    for r in range(K):
        m = rank[tr] == r
        w[m] /= w[m].sum()
    w /= w.sum()
    w_t = torch.tensor(w, dtype=torch.float, device=dev)
    tr_t = torch.tensor(tr, device=dev)
    y_all = torch.tensor(rank.astype(np.int64), device=dev)

    questions = make_questions(va, rank, player, color, n_per_size=1000) if len(va) else []
    bt = Batcher(data, dev, extra=load_extra(data)[0] if args.capt else None)
    model = SeqModel(d=args.d, layers=args.layers, extra=args.capt).to(dev)
    json.dump(vars(args), open(os.path.join(out_dir, "args.json"), "w"))
    P("params", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.98))
    warm = 1000
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))

    t0 = time.time()
    run_loss = run_acc = 0.0
    for step in range(1, args.steps + 1):
        g = tr_t[torch.multinomial(w_t, args.bs, replacement=True)]
        sym = torch.randint(0, 8, (args.bs,), device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(*bt.make(g, sym))
        y = y_all[g]
        loss = F.cross_entropy(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        run_loss += loss.item() if step % 50 == 0 else 0
        if step % 500 == 0:
            P(f"step {step} loss {run_loss / 10:.4f} lr {sched.get_last_lr()[0]:.2e} "
              f"{(time.time() - t0) / step * 1000:.0f} ms/step")
            run_loss = 0.0
        if (step % args.eval_every == 0 or step == args.steps) and len(va):
            logp = np.zeros((len(rank), K), np.float32)
            logp[va] = predict(model, bt, va)
            pred = logp[va].argmax(1)
            acc = (pred == rank[va]).mean()
            within1 = (np.abs(pred - rank[va]) <= 1).mean()
            res = eval_questions(logp, questions)
            best = max(res, key=lambda a: res[a]["all"])
            P(f"[eval {step}] game acc {acc:.4f} within1 {within1:.4f} | best alpha {best}: "
              + json.dumps({k: round(v, 4) for k, v in res[best].items()}, default=str))
            P("  all alphas: " + json.dumps({a: round(r['all'], 4) for a, r in res.items()}))
        if step % args.eval_every == 0 or step == args.steps:
            torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    P("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
