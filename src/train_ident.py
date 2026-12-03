"""封閉集合的玩家辨識微調：對手一定是訓練玩家之一，所以直接把 8,007 位玩家當類別訓練分類器。

從競賽一的 fb3（風格嵌入，對比學習）出發，加一個餘弦分類頭（初始化成每位玩家的平均指紋，
所以第 0 步就等於現在的比對方式），用 CosFace 損失在「非驗證玩家」的全部棋局上微調。
驗證玩家的棋局完全不進訓練（它們是第二層的題目）；推論時驗證玩家的指紋用微調後的編碼器重算。
輸出 work/ident/<name>.pt：model（SeqStyle 權重）、args、W（類別權重）、pid（類別 → 玩家編號）。
用法：python train_ident.py --name id1 --steps 15000
"""
import argparse
import math
import os
import queue
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oppid_nn import C1, WORK, G, SeqSampler, SeqStyle, embed2   # noqa: E402

import numpy as np
import torch
import torch.nn.functional as F

from nn2 import to_dev

import importlib.util   # 本專案的 common.py（競賽一的 src 在 sys.path 前面，同名模組要用路徑載入）
_spec = importlib.util.spec_from_file_location("c2common", os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py"))
_c2 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_c2)
split_players = _c2.split_players


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="id1")
    ap.add_argument("--init", default="fb3")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--head_lr", type=float, default=2e-3)
    ap.add_argument("--s", type=float, default=30.0)
    ap.add_argument("--m", type=float, default=0.15)
    ap.add_argument("--crop", type=float, default=0.5)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--all", action="store_true", help="全部玩家（含驗證玩家）都當類別；驗證時須搭配 oppid_nn.py --valx")
    args = ap.parse_args()
    out = os.path.join(WORK, "ident"); os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, f"{args.name}_log.txt"), "a", encoding="utf-8")

    def Pr(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

    Pr("args", vars(args))
    d = np.load(os.path.join(WORK, "data.npz"))
    rank, pl = d["rank"], d["player"]
    is_val = split_players(rank, pl)
    tr = G(d["moves"], d["offsets"], d["hd"], d["color"])
    ck = torch.load(os.path.join(C1, "models", f"{args.init}_best.pt"), map_location="cuda", weights_only=False)
    a = ck["args"]
    model = SeqStyle(a["d"], a["layers"], T=a["T"], drop=0.1).cuda()
    model.load_state_dict(ck["model"])
    T = a["T"]
    gids = np.arange(len(pl)) if args.all else np.flatnonzero(~is_val)
    pid, y_all = np.unique(pl[gids], return_inverse=True)
    n_cls = len(pid)
    order = np.argsort(y_all, kind="stable")
    by_p = np.split(gids[order], np.cumsum(np.bincount(y_all))[:-1])
    cnt = np.array([len(x) for x in by_p]); pw = np.sqrt(cnt); pw /= pw.sum()
    # 類別權重初始化：init 模型的平均指紋
    E0 = np.load(os.path.join(WORK, "oppid_nn", f"{args.init}_train_emb.npy"), mmap_mode="r")
    W0 = np.zeros((n_cls, 256), np.float32)
    for c in range(n_cls):
        W0[c] = np.asarray(E0[by_p[c]], np.float32).mean(0)
    W = torch.nn.Parameter(F.normalize(torch.tensor(W0, device="cuda"), dim=1))
    Pr(f"train games {len(gids)} classes {n_cls}")
    S = SeqSampler(tr, T)

    def producer(q, seed):
        rng = np.random.default_rng(seed)
        while True:
            ps = rng.choice(n_cls, args.bs, p=pw)
            g = np.array([by_p[p][rng.integers(len(by_p[p]))] for p in ps])
            b = S.batch(g)
            pos = b[0]
            for i in np.flatnonzero(rng.random(len(g)) < args.crop):
                pos[i, rng.integers(60, T + 1):] = -1
            q.put((b, ps))

    q = queue.Queue(maxsize=8)
    for s in range(3):
        threading.Thread(target=producer, args=(q, 1000 + s), daemon=True).start()
    opt = torch.optim.AdamW([{"params": model.parameters(), "lr": args.lr, "weight_decay": 0.05},
                             {"params": [W], "lr": args.head_lr, "weight_decay": 0.0}])
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: min(1, (st + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, st / args.steps))))
    t0 = time.time(); la = aa = 0.0
    for step in range(1, args.steps + 1):
        b, y = q.get()
        b = to_dev(b); y = torch.from_numpy(y).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = model(*b)
        cos = F.normalize(e.float(), dim=1) @ F.normalize(W, dim=1).T
        logits = args.s * (cos - args.m * F.one_hot(y, n_cls))
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        la += loss.item(); aa += (cos.argmax(1) == y).float().mean().item()
        if args.bench and step == 100:
            torch.cuda.synchronize()
            Pr(f"bench {(time.time() - t0) / 100 * 1000:.0f} ms/step, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
            return
        if step % 500 == 0:
            Pr(f"step {step} loss {la / 500:.3f} train top1 {aa / 500:.3f} {time.time() - t0:.0f}s")
            la = aa = 0.0
        if step % 5000 == 0 or step == args.steps:
            torch.save({"model": model.state_dict(), "args": a, "W": F.normalize(W.detach(), dim=1).cpu().numpy(),
                        "pid": pid, "step": step}, os.path.join(out, f"{args.name}.pt"))
    Pr("done")


if __name__ == "__main__":
    main()
