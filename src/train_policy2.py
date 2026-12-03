"""落子模型 v2：雙方的手都訓練。20 個輸出 = 10 個「目標玩家是等級 r 時，他自己的落子」
+ 10 個「目標玩家是等級 r 時，他對手的落子」。

對手的手比自己的手更能判斷等級（每盤對手不同，個人偏差會互相抵銷），所以直接把它放進訓練。
推論：每盤回傳 (自己手的平均 log 機率 K 維, 對手手的平均 log 機率 K 維)。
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

from common import K, WORK, eval_questions, load_data, make_questions, split_players
from train_cnn import NPLANES, Boards, ResBlock
from train_policy import strip_move


def player_folds(player, nfolds=2, seed=123):
    """每位玩家的折編號（依玩家代碼索引）。"""
    return np.random.default_rng(seed).integers(0, nfolds, int(player.max()) + 1)


class PolicyNet2(nn.Module):
    def __init__(self, c=160, blocks=10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(NPLANES, c, 5, padding=2, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.blocks = nn.Sequential(*[ResBlock(c) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Conv2d(c, c // 2, 1, bias=False), nn.BatchNorm2d(c // 2), nn.ReLU(),
                                  nn.Conv2d(c // 2, 2 * K, 1))
        self.rank_bias = nn.Parameter(torch.zeros(2 * K, 361))

    def forward(self, x):
        h = self.head(self.blocks(self.stem(x))).flatten(2) + self.rank_bias
        occupied = (x[:, 0] + x[:, 1]).flatten(1) > 0
        return h.float().masked_fill(occupied[:, None], -1e4)


@torch.no_grad()
def game_loglik2(model, boards, games, bs=24):
    """每盤全部的手。回傳 own (n, K)、opp (n, K)：各自手的平均 log 機率。"""
    model.eval()
    own = np.zeros((len(games), K), np.float32)
    opp = np.zeros((len(games), K), np.float32)
    dev = boards.dev
    for i in range(0, len(games), bs):
        g = torch.as_tensor(games[i:i + bs], device=dev)
        L = boards.len[g]
        Lm = int(L.max())
        t = torch.arange(Lm, device=dev)[None].expand(len(g), -1)
        valid = t < L[:, None]
        t = torch.where(valid, t, 0)
        is_opp = (t % 2) != boards.pcol[g][:, None]
        gg = g[:, None].expand_as(t).reshape(-1)
        tt = t.reshape(-1)
        res = []
        for j in range(0, len(gg), 2048):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = boards.planes(gg[j:j + 2048], tt[j:j + 2048], torch.zeros_like(gg[j:j + 2048]))
                mv = x[:, 6].flatten(1).argmax(1)
                lg = model(strip_move(x).to(memory_format=torch.channels_last))
            lp = F.log_softmax(lg, -1)
            res.append(lp.gather(2, mv[:, None, None].expand(-1, 2 * K, 1)).squeeze(2))
        lp = torch.cat(res).view(len(g), Lm, 2 * K)
        mo = (valid & ~is_opp)[..., None].float()
        mp = (valid & is_opp)[..., None].float()
        own[i:i + bs] = ((lp[..., :K] * mo).sum(1) / mo.sum(1)).cpu().numpy()
        opp[i:i + bs] = ((lp[..., K:] * mp).sum(1) / mp.sum(1)).cpu().numpy()
    model.train()
    return own, opp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pol_v2")
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--P", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--c", type=int, default=160)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--eval_every", type=int, default=5000)
    ap.add_argument("--eval_q", type=int, default=250, help="訓練中驗證每種盤數幾題")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--fold", type=int, default=-1, help="玩家交叉折：這一折的玩家不參與訓練")
    ap.add_argument("--nfolds", type=int, default=2)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--init", default="", help="從既有模型（work/<name>/model.pt）接續訓練，重新開始學習率排程")
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    out_dir = os.path.join(WORK, args.name)
    os.makedirs(out_dir, exist_ok=True)
    cfg = dict(vars(args), v2=True)
    json.dump(cfg, open(os.path.join(out_dir, "args.json"), "w"))
    log = open(os.path.join(out_dir, "log.txt"), "a", encoding="utf-8")

    def Pr(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + "\n"); log.flush()

    Pr("args", cfg)
    data = load_data()
    cap = np.load(os.path.join(WORK, "captures.npz"))
    rank, player, color, hd = data["rank"], data["player"], data["color"], data["hd"]
    is_val = split_players(rank, player)
    usable = hd <= 1
    if args.full:
        is_val[:] = False
    if args.fold >= 0:
        is_val = player_folds(player, args.nfolds)[player] == args.fold
    tr = np.flatnonzero(usable & ~is_val)
    va = np.flatnonzero(usable & is_val)
    n_p = np.bincount(player[tr], minlength=player.max() + 1)
    w = 1.0 / np.sqrt(n_p[player[tr]])
    for r in range(K):
        m = rank[tr] == r
        w[m] /= w[m].sum()
    w_t = torch.tensor(w / w.sum(), dtype=torch.float, device=dev)
    tr_t = torch.tensor(tr, device=dev)
    y_all = torch.tensor(rank.astype(np.int64), device=dev)
    questions, need = [], None
    if len(va):
        questions = make_questions(va, rank, player, color, n_per_size=args.eval_q)
        need = np.unique(np.concatenate([gs for _, _, gs in questions]))
    Pr(f"train games {len(tr)}, val games {len(va)}, eval games {0 if need is None else len(need)}")

    boards = Boards(data["moves"], data["offsets"], cap["removed_at"], hd, color, dev)
    model = PolicyNet2(args.c, args.blocks).to(dev).to(memory_format=torch.channels_last)
    Pr("params", sum(p.numel() for p in model.parameters()))
    if args.init:
        model.load_state_dict(torch.load(os.path.join(WORK, args.init, "model.pt"), map_location=dev))
        Pr("init from", args.init)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = 1000
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))

    t0 = time.time()
    run_loss = run_acc = 0.0
    for step in range(1, args.steps + 1):
        g = tr_t[torch.multinomial(w_t, args.games, replacement=True)]
        t = (torch.rand(args.games, args.P, device=dev) * boards.len[g][:, None]).long()   # 雙方任一手
        is_opp = (t % 2) != boards.pcol[g][:, None]
        gg = g[:, None].expand(-1, args.P).reshape(-1)
        sym = torch.randint(0, 8, (args.games,), device=dev)[:, None].expand(-1, args.P).reshape(-1)
        head = y_all[gg] + K * is_opp.reshape(-1).long()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = boards.planes(gg, t.reshape(-1), sym)
            mv = x[:, 6].flatten(1).argmax(1)
            lg = model(strip_move(x).to(memory_format=torch.channels_last))
        lg_r = lg[torch.arange(len(head), device=dev), head]
        loss = F.cross_entropy(lg_r, mv)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step(); sched.step()
        if step % 50 == 0:
            run_loss += loss.item()
            run_acc += (lg_r.argmax(1) == mv).float().mean().item()
        if args.bench and step == 200:
            torch.cuda.synchronize()
            Pr(f"bench: {(time.time() - t0) / 200 * 1000:.0f} ms/step, peak GB "
               f"{torch.cuda.max_memory_allocated() / 1e9:.2f}")
            return
        if step % 500 == 0:
            Pr(f"step {step} loss {run_loss / 10:.4f} move acc {run_acc / 10:.3f} "
               f"lr {sched.get_last_lr()[0]:.2e} {(time.time() - t0) / step * 1000:.0f} ms/step")
            run_loss = run_acc = 0.0
        if (step % args.eval_every == 0 or step == args.steps) and questions:
            te = time.time()
            own, opp = game_loglik2(model, boards, need)
            for label, src in (("own", own), ("opp", opp), ("own+opp", own + opp)):
                logp = np.zeros((len(rank), K), np.float32)
                logp[need] = src
                res = eval_questions(logp, questions, alphas=(5, 10, 20, 40))
                best = max(res, key=lambda a: res[a]["all"])
                Pr(f"[eval {step}] {label}: best alpha {best} "
                   + json.dumps({k: round(v, 4) for k, v in res[best].items()}, default=str))
            Pr(f"  eval took {time.time() - te:.0f}s")
        if step % args.eval_every == 0 or step == args.steps:
            torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    Pr("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
