"""用落子模型 v2 算測試集與驗證棋局（KataGo 分析過的那批，每位玩家最多 40 盤）的自己 / 對手似然。

用法：python compute2.py --pol pol_v2
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from common import WORK, load_data
from train_cnn import Boards
from train_policy2 import PolicyNet2, game_loglik2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pol", default="pol_v2")
    args = ap.parse_args()
    dev = "cuda"
    out = os.path.join(WORK, args.pol)
    cfg = json.load(open(os.path.join(out, "args.json")))
    global game_loglik2
    if cfg.get("disc"):
        from train_disc import DiscNet, game_logp
        model, game_loglik2 = DiscNet(cfg["c"], cfg["blocks"]), game_logp
    elif cfg.get("se"):
        from train_se import SeNet, game_se
        model, game_loglik2 = SeNet(cfg["c"], cfg["blocks"]), game_se
    else:
        model = PolicyNet2(cfg["c"], cfg["blocks"])
    model = model.to(dev).to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(os.path.join(out, "model.pt"), map_location=dev))
    d = load_data()
    cap = np.load(os.path.join(WORK, "captures.npz"))
    t0 = time.time()
    tb = Boards(d["t_moves"], d["t_offsets"], cap["t_removed_at"], d["t_hd"], d["t_color"], dev)
    own, opp = game_loglik2(model, tb, np.arange(len(d["t_q"])))
    np.save(os.path.join(out, "test_ll.npy"), own); np.save(os.path.join(out, "test_ll_opp.npy"), opp)
    print(f"test done {time.time() - t0:.0f}s", flush=True)
    del tb
    va = np.load(os.path.join(WORK, "kata", "val_games.npy"))
    b = Boards(d["moves"], d["offsets"], cap["removed_at"], d["hd"], d["color"], dev)
    own, opp = game_loglik2(model, b, va)
    np.save(os.path.join(out, "val_ll.npy"), own); np.save(os.path.join(out, "val_ll_opp.npy"), opp)
    np.save(os.path.join(out, "val_ll_games.npy"), va)
    print(f"val done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
