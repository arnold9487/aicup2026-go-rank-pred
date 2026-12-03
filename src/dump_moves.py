"""把落子模型 v2 對每一手的 10 維 log 機率存下來（自己的手用「自己」那組輸出，對手的手用「對手」那組）。

對象：KataGo 分析過的同一批棋局（test / val / train 抽樣），順序與 work/kata/feat_<set>.npz 的 games 相同。
輸出 work/<pol>/moves_<set>.npz：games, offsets, lp (float16, 手數 x K), top (bool, 實際落點是否為該輸出的第一選擇不存，省空間)

用法：python dump_moves.py --pol pol_v2
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn.functional as F

from common import K, WORK, load_data
from train_cnn import Boards
from train_policy import strip_move
from train_policy2 import PolicyNet2


@torch.no_grad()
def dump(model, boards, games, bs=24):
    model.eval()
    dev = boards.dev
    L_all = boards.len[torch.as_tensor(games, device=dev)].cpu().numpy()
    off = np.concatenate([[0], np.cumsum(L_all)])
    out = np.zeros((off[-1], K), np.float16)
    for i in range(0, len(games), bs):
        g = torch.as_tensor(games[i:i + bs], device=dev)
        L = boards.len[g]
        Lm = int(L.max())
        t = torch.arange(Lm, device=dev)[None].expand(len(g), -1)
        valid = t < L[:, None]
        t = torch.where(valid, t, 0)
        is_opp = ((t % 2) != boards.pcol[g][:, None]).reshape(-1)
        gg = g[:, None].expand_as(t).reshape(-1)
        tt = t.reshape(-1)
        res = []
        for j in range(0, len(gg), 2048):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = boards.planes(gg[j:j + 2048], tt[j:j + 2048], torch.zeros_like(gg[j:j + 2048]))
                mv = x[:, 6].flatten(1).argmax(1)
                lg = model(strip_move(x).to(memory_format=torch.channels_last))
            lp = F.log_softmax(lg, -1).gather(2, mv[:, None, None].expand(-1, 2 * K, 1)).squeeze(2)
            res.append(torch.where(is_opp[j:j + 2048, None], lp[:, K:], lp[:, :K]))
        lp = torch.cat(res).view(len(g), Lm, K).cpu().numpy()
        v = valid.cpu().numpy()
        for r in range(len(g)):
            out[off[i + r]:off[i + r + 1]] = lp[r, v[r]]
    return off, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pol", default="pol_v2")
    args = ap.parse_args()
    dev = "cuda"
    out = os.path.join(WORK, args.pol)
    cfg = json.load(open(os.path.join(out, "args.json")))
    model = PolicyNet2(cfg["c"], cfg["blocks"]).to(dev).to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(os.path.join(out, "model.pt"), map_location=dev))
    d = load_data()
    cap = np.load(os.path.join(WORK, "captures.npz"))
    t0 = time.time()
    for name in ("test", "val", "train"):
        path = os.path.join(out, f"moves_{name}.npz")
        if os.path.exists(path):
            continue
        games = np.load(os.path.join(WORK, "kata", f"feat_{name}.npz"))["games"]
        if name == "test":
            b = Boards(d["t_moves"], d["t_offsets"], cap["t_removed_at"], d["t_hd"], d["t_color"], dev)
        else:
            b = Boards(d["moves"], d["offsets"], cap["removed_at"], d["hd"], d["color"], dev)
        off, lp = dump(model, b, games)
        np.savez(path, games=games, offsets=off, lp=lp)
        del b
        torch.cuda.empty_cache()
        print(f"{name} done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
