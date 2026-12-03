"""棋盤 CNN：看「目標玩家落子前的盤面 + 實際落點」判斷棋力。

每盤隨機抽 P 個目標玩家的手，各自重建盤面（用 captures.npz 的 removed_at 在 GPU 上即時算），
ResNet 對每個局面輸出 10 級 logits，同一盤取平均當作該盤的 logits。
整題預測沿用 common.py：各盤 log 機率相加後做期望得分決策。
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

from common import (K, RANKS, ROOT, WORK, aggregate, decide, eval_questions, load_data,
                    make_questions, split_players)
from train_seq import symmetry_table

NPLANES = 11


class Boards:
    """在 GPU 上重建任意 (盤, 第 t 手) 落子前的盤面與特徵平面。"""

    def __init__(self, moves, offsets, removed_at, hd, pcolor, device):
        self.moves = torch.tensor(moves.astype(np.int16), device=device)
        self.rem = torch.tensor(removed_at.astype(np.int16), device=device)
        self.start = torch.tensor(offsets[:-1], device=device)
        self.len = torch.tensor(np.diff(offsets), device=device)
        self.hd = torch.tensor(np.minimum(hd, 1).astype(np.float32), device=device)
        self.pcol = torch.tensor(pcolor.astype(np.int64), device=device)
        self.sym = symmetry_table().to(device)
        self.dev = device

    def target_times(self, g, P, gen=None):
        """每盤抽 P 個目標玩家落子的手數 t（目標玩家執黑時 t 為偶數）。"""
        L = self.len[g]
        n_own = (L - self.pcol[g] + 1) // 2
        u = torch.rand(len(g), P, device=self.dev, generator=gen)
        k = (u * n_own[:, None]).long()
        return k * 2 + self.pcol[g][:, None]

    def planes(self, g, t, sym):
        """g, t, sym：同長度 1D。回傳 (N, NPLANES, 19, 19)。"""
        N = len(g)
        T = int(t.max()) + 1
        ar = torch.arange(T, device=self.dev)
        idx = self.start[g][:, None] + ar[None]
        before = ar[None] < t[:, None]
        idx = torch.where(ar[None] <= t[:, None], idx, 0)
        tok = self.moves[idx].long()
        rem = self.rem[idx].long()
        coord = self.sym[sym[:, None], tok & 511]
        white = (tok >> 9) & 1
        # 「自己」= 第 t 手的落子方（黑先、嚴格輪流，所以 t 為奇數是白）。
        # 對目標玩家的手而言與 pcol 相同；這樣對手的手也能用同一套平面。
        me = (t % 2)[:, None]
        present = before & ((rem < 0) | (rem >= t[:, None]))
        onboard = coord < 361
        x = torch.zeros(N, NPLANES, 362, device=self.dev)
        rows = torch.arange(N, device=self.dev)[:, None].expand_as(coord)
        # 0: 自己的子 1: 對方的子
        m = present & onboard
        x.index_put_((rows[m], (white != me)[m].long(), coord[m]), torch.ones(int(m.sum()), device=self.dev),
                     accumulate=True)
        # 2-5: 前 1-4 手的位置
        for k in range(1, 5):
            tk = t - k
            ok = tk >= 0
            c = coord[torch.arange(N, device=self.dev), tk.clamp(min=0)]
            x[ok, 1 + k, c[ok]] = 1.0
        # 6: 實際落點
        c_now = coord[torch.arange(N, device=self.dev), t]
        x[torch.arange(N, device=self.dev), 6, c_now] = 1.0
        # 7: 空點 8: 全 1 9: 讓子 10: 手數
        x[:, 7] = 1 - x[:, 0] - x[:, 1]
        x[:, 8] = 1.0
        x[:, 9] = self.hd[g][:, None]
        x[:, 10] = (t.float() / 300.0)[:, None]
        return x[:, :, :361].view(N, NPLANES, 19, 19)


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        return F.relu(x + self.b2(self.c2(y)))


class BoardNet(nn.Module):
    def __init__(self, c=96, blocks=6):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(NPLANES, c, 5, padding=2, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.blocks = nn.Sequential(*[ResBlock(c) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Linear(2 * c, 256), nn.ReLU(), nn.Linear(256, K))

    def forward(self, x):
        h = self.blocks(self.stem(x))
        h = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)
        return self.head(h)


@torch.no_grad()
def predict_games(model, boards, games, P=48, bs=64, tta=2):
    """每盤固定抽 P 個局面（固定亂數種子），平均 logits 後回傳 log 機率。"""
    model.eval()
    gen = torch.Generator(device=boards.dev).manual_seed(123)
    out = np.zeros((len(games), K), np.float32)
    for i in range(0, len(games), bs):
        g = torch.as_tensor(games[i:i + bs], device=boards.dev)
        t = boards.target_times(g, P, gen)
        gg = g[:, None].expand(-1, P).reshape(-1)
        acc = 0
        for s in range(tta):
            sym = torch.full_like(gg, s * 5 % 8)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(boards.planes(gg, t.reshape(-1), sym).to(memory_format=torch.channels_last))
            acc = acc + lg.float().view(len(g), P, K).mean(1)
        out[i:i + bs] = F.log_softmax(acc / tta, -1).cpu().numpy()
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="cnn_v1")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--games", type=int, default=64, help="每步幾盤")
    ap.add_argument("--P", type=int, default=16, help="每盤抽幾個局面")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--c", type=int, default=96)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--eval_every", type=int, default=5000)
    ap.add_argument("--eval_games", type=int, default=30000, help="驗證時最多用幾盤（省時間）")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    out_dir = os.path.join(WORK, args.name)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(vars(args), open(os.path.join(out_dir, "args.json"), "w"))
    log = open(os.path.join(out_dir, "log.txt"), "a", encoding="utf-8")

    def Pr(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + "\n"); log.flush()

    Pr("args", vars(args))
    data = load_data()
    cap = np.load(os.path.join(WORK, "captures.npz"))
    rank, player, color, hd = data["rank"], data["player"], data["color"], data["hd"]
    is_val = split_players(rank, player)
    usable = hd <= 1
    if args.full:
        is_val[:] = False
    tr = np.flatnonzero(usable & ~is_val)
    va = np.flatnonzero(usable & is_val)
    Pr(f"train games {len(tr)}, val games {len(va)}")
    n_p = np.bincount(player[tr], minlength=player.max() + 1)
    w = 1.0 / np.sqrt(n_p[player[tr]])
    for r in range(K):
        m = rank[tr] == r
        w[m] /= w[m].sum()
    w_t = torch.tensor(w / w.sum(), dtype=torch.float, device=dev)
    tr_t = torch.tensor(tr, device=dev)
    y_all = torch.tensor(rank.astype(np.int64), device=dev)

    # 驗證：只用出題會用到的盤，最多 eval_games 盤
    questions = []
    if len(va):
        questions = make_questions(va, rank, player, color, n_per_size=1000)
        need = np.unique(np.concatenate([gs for _, _, gs in questions]))
        va_eval = need if len(need) <= args.eval_games else need
        Pr(f"val questions {len(questions)}, games needed {len(va_eval)}")

    boards = Boards(data["moves"], data["offsets"], cap["removed_at"], hd, color, dev)
    model = BoardNet(args.c, args.blocks).to(dev).to(memory_format=torch.channels_last)
    Pr("params", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = 1000
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))

    t0 = time.time()
    run = 0.0
    for step in range(1, args.steps + 1):
        g = tr_t[torch.multinomial(w_t, args.games, replacement=True)]
        t = boards.target_times(g, args.P)
        gg = g[:, None].expand(-1, args.P).reshape(-1)
        sym = torch.randint(0, 8, (args.games,), device=dev)[:, None].expand(-1, args.P).reshape(-1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = boards.planes(gg, t.reshape(-1), sym).to(memory_format=torch.channels_last)
            lg = model(x).float().view(args.games, args.P, K)
        # 局面層級與整盤層級各一份損失
        loss = 0.5 * F.cross_entropy(lg.reshape(-1, K), y_all[gg]) + \
            0.5 * F.cross_entropy(lg.mean(1), y_all[g])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step(); sched.step()
        if step % 50 == 0:
            run += loss.item()
        if args.bench and step == 200:
            torch.cuda.synchronize()
            Pr(f"bench: {(time.time() - t0) / 200 * 1000:.0f} ms/step, peak GB "
               f"{torch.cuda.max_memory_allocated() / 1e9:.2f}")
            return
        if step % 500 == 0:
            Pr(f"step {step} loss {run / 10:.4f} lr {sched.get_last_lr()[0]:.2e} "
               f"{(time.time() - t0) / step * 1000:.0f} ms/step")
            run = 0.0
        if (step % args.eval_every == 0 or step == args.steps) and questions:
            logp = np.zeros((len(rank), K), np.float32)
            logp[va_eval] = predict_games(model, boards, va_eval)
            acc = (logp[va_eval].argmax(1) == rank[va_eval]).mean()
            res = eval_questions(logp, questions, alphas=(0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0))
            best = max(res, key=lambda a: res[a]["all"])
            Pr(f"[eval {step}] game acc {acc:.4f} | best alpha {best}: "
               + json.dumps({k: round(v, 4) for k, v in res[best].items()}, default=str))
        if step % args.eval_every == 0 or step == args.steps:
            torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    Pr("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
