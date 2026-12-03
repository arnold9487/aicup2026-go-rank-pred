"""分等級的落子模型：共用 ResNet 主幹，10 個等級各一個落子輸出（361 點）。

訓練：只用目標玩家（等級已知）的手，損失只算該玩家等級那個輸出的交叉熵。
推論：對一盤棋目標玩家的每一手，取 10 個等級輸出中「實際落點」的 log 機率，
      全部加總得到 10 維的 log 似然，等同於「這些手最像哪個等級的人下的」。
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


class PolicyNet(nn.Module):
    def __init__(self, c=128, blocks=8):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(NPLANES, c, 5, padding=2, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.blocks = nn.Sequential(*[ResBlock(c) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Conv2d(c, c // 2, 1, bias=False), nn.BatchNorm2d(c // 2), nn.ReLU(),
                                  nn.Conv2d(c // 2, K, 1))
        # 每個等級整體的偏移，讓各等級的落子分布可以有共同差異
        self.rank_bias = nn.Parameter(torch.zeros(K, 361))

    def forward(self, x):
        """回傳 (N, K, 361) 的落子 logits，已把有子的點遮掉。"""
        h = self.head(self.blocks(self.stem(x))).flatten(2) + self.rank_bias
        occupied = (x[:, 0] + x[:, 1]).flatten(1) > 0
        return h.float().masked_fill(occupied[:, None], -1e4)


def strip_move(x):
    """輸入平面去掉「實際落點」(第 6 平面)，避免洩漏答案。"""
    x = x.clone()
    x[:, 6] = 0
    return x


@torch.no_grad()
def game_loglik(model, boards, games, P=None, bs=32, tta=1):
    """每盤：目標玩家所有手（或抽 P 手）在 10 個等級下的平均 log 機率，回傳 (n_games, K)。

    用「平均」而不是「加總」，讓不同長度的棋局尺度一致；整題彙整時再乘以 alpha。
    """
    model.eval()
    out = np.zeros((len(games), K), np.float32)
    gen = torch.Generator(device=boards.dev).manual_seed(321)
    for i in range(0, len(games), bs):
        g = torch.as_tensor(games[i:i + bs], device=boards.dev)
        if P is None:
            n_own = (boards.len[g] - boards.pcol[g] + 1) // 2
            Pm = int(n_own.max())
            k = torch.arange(Pm, device=boards.dev)[None].expand(len(g), -1)
            valid = k < n_own[:, None]
            t = torch.where(valid, k * 2 + boards.pcol[g][:, None], boards.pcol[g][:, None])
        else:
            t = boards.target_times(g, P, gen)
            valid = torch.ones_like(t, dtype=torch.bool)
        gg = g[:, None].expand_as(t).reshape(-1)
        tt = t.reshape(-1)
        acc = 0
        for s in range(tta):
            sym = torch.full_like(gg, s * 5 % 8)
            res = []
            for j in range(0, len(gg), 2048):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x = boards.planes(gg[j:j + 2048], tt[j:j + 2048], sym[j:j + 2048])
                    mv = x[:, 6].flatten(1).argmax(1)
                    lg = model(strip_move(x).to(memory_format=torch.channels_last))
                lp = F.log_softmax(lg, -1)
                res.append(lp.gather(2, mv[:, None, None].expand(-1, K, 1)).squeeze(2))
            acc = acc + torch.cat(res).view(len(g), -1, K)
        lp = acc / tta
        lp = (lp * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        out[i:i + bs] = lp.cpu().numpy()
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pol_v1")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--P", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--c", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--eval_every", type=int, default=5000)
    ap.add_argument("--eval_P", type=int, default=40, help="驗證時每盤抽幾手（省時間）")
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
        questions = make_questions(va, rank, player, color, n_per_size=1000)
        need = np.unique(np.concatenate([gs for _, _, gs in questions]))
    Pr(f"train games {len(tr)}, val games {len(va)}, eval games {0 if need is None else len(need)}")

    boards = Boards(data["moves"], data["offsets"], cap["removed_at"], hd, color, dev)
    model = PolicyNet(args.c, args.blocks).to(dev).to(memory_format=torch.channels_last)
    Pr("params", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = 1000
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))

    t0 = time.time()
    run_loss = run_acc = run_rk = 0.0
    for step in range(1, args.steps + 1):
        g = tr_t[torch.multinomial(w_t, args.games, replacement=True)]
        t = boards.target_times(g, args.P)
        gg = g[:, None].expand(-1, args.P).reshape(-1)
        sym = torch.randint(0, 8, (args.games,), device=dev)[:, None].expand(-1, args.P).reshape(-1)
        y = y_all[gg]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = boards.planes(gg, t.reshape(-1), sym)
            mv = x[:, 6].flatten(1).argmax(1)
            lg = model(strip_move(x).to(memory_format=torch.channels_last))
        lg_r = lg[torch.arange(len(y), device=dev), y]       # 該玩家等級的落子輸出
        loss = F.cross_entropy(lg_r, mv)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step(); sched.step()
        if step % 50 == 0:
            with torch.no_grad():
                run_loss += loss.item()
                run_acc += (lg_r.argmax(1) == mv).float().mean().item()
                # 各等級對實際落點的 log 機率，取最大者當單手的等級猜測
                lp = F.log_softmax(lg, -1).gather(2, mv[:, None, None].expand(-1, K, 1)).squeeze(2)
                run_rk += (lp.view(args.games, args.P, K).sum(1).argmax(1) == y_all[g]).float().mean().item()
        if args.bench and step == 200:
            torch.cuda.synchronize()
            Pr(f"bench: {(time.time() - t0) / 200 * 1000:.0f} ms/step, peak GB "
               f"{torch.cuda.max_memory_allocated() / 1e9:.2f}")
            return
        if step % 500 == 0:
            Pr(f"step {step} loss {run_loss / 10:.4f} move acc {run_acc / 10:.3f} "
               f"rank acc(16手) {run_rk / 10:.3f} lr {sched.get_last_lr()[0]:.2e} "
               f"{(time.time() - t0) / step * 1000:.0f} ms/step")
            run_loss = run_acc = run_rk = 0.0
        if (step % args.eval_every == 0 or step == args.steps) and questions:
            te = time.time()
            logp = np.zeros((len(rank), K), np.float32)
            logp[need] = game_loglik(model, boards, need, P=args.eval_P)
            acc = (logp[need].argmax(1) == rank[need]).mean()
            # 每盤是「平均每手」的 log 似然，乘上手數級距的 alpha 後加總
            res = eval_questions(logp, questions, alphas=(5, 10, 20, 40, 80))
            best = max(res, key=lambda a: res[a]["all"])
            Pr(f"[eval {step}] ({time.time() - te:.0f}s) game acc {acc:.4f} | best alpha {best}: "
               + json.dumps({k: round(v, 4) for k, v in res[best].items()}, default=str))
            Pr("  all alphas: " + json.dumps({a: round(r['all'], 4) for a, r in res.items()}))
        if step % args.eval_every == 0 or step == args.steps:
            torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    Pr("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
