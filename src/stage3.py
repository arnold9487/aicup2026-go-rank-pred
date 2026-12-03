"""合併多個來源的第二層（條件 logit）。來源：落子模型的自己 / 對手似然、KataGo 單盤 GBM。

所有來源限制在共同的驗證棋局（KataGo 只分析了每位驗證玩家最多 40 盤）。
用法：python stage3.py --pol pol_v1 [--combos own+opp,own+opp+kata]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from common import WORK, load_data
from gbm import write_sub
from stage2 import run_cl


def center(a):
    return a - a.mean(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pol", default="pol_v1")
    ap.add_argument("--combos", default="own+opp,kata,own+opp+kata")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pol2", default=None, help="第二個落子模型，來源名稱 own2 / opp2")
    ap.add_argument("--restrict", default=None, help="來源名稱：所有組合都限制在這個來源有的棋局")
    args = ap.parse_args()
    data = load_data()
    src = load_sources(data, args.pol, args.pol2)
    run_combos(data, src, args)


def load_sources(data, pol, pol2=None):
    """回傳 {來源名稱: (驗證棋局, 驗證每盤特徵, 測試每盤特徵)}。"""
    pd_, kd = os.path.join(WORK, pol), os.path.join(WORK, "kata")
    pg = np.load(os.path.join(pd_, "val_ll_games.npy"))
    src = {
        "own": (pg, center(np.load(os.path.join(pd_, "val_ll.npy"))), center(np.load(os.path.join(pd_, "test_ll.npy")))),
        "opp": (pg, center(np.load(os.path.join(pd_, "val_ll_opp.npy"))),
                center(np.load(os.path.join(pd_, "test_ll_opp.npy")))),
    }
    for tag in ("ownx", "oppx"):       # 反色評估：自己的手用對手頭、對手的手用自己頭
        if os.path.exists(os.path.join(pd_, f"val_ll_{tag}.npy")):
            src[tag] = (pg, center(np.load(os.path.join(pd_, f"val_ll_{tag}.npy"))),
                        center(np.load(os.path.join(pd_, f"test_ll_{tag}.npy"))))
    hdir = os.path.join(WORK, "human")       # Human-SL 每盤等級 log 機率（human_feat.py）
    for tag in ("h", "v", "hv"):
        if os.path.exists(os.path.join(hdir, f"test_logp_{tag}.npy")):
            src["hum_" + tag] = (np.load(os.path.join(hdir, "val_games.npy")),
                                 np.load(os.path.join(hdir, f"val_logp_{tag}.npy")),
                                 np.load(os.path.join(hdir, f"test_logp_{tag}.npy")))
    for tag in ("ll", "llk", "j", "own", "opp", "oppg"):
        pre = "gs" if tag in ("own", "opp", "oppg") else "gg"
        if os.path.exists(os.path.join(pd_, f"{pre}_{tag}_val.npy")):
            src[("gs_" if tag in ("own", "opp", "oppg") else "gg_") + tag] = (np.load(os.path.join(kd, "val_games.npy")),
                                np.load(os.path.join(pd_, f"{pre}_{tag}_val.npy")),
                                np.load(os.path.join(pd_, f"{pre}_{tag}_test.npy")))
    if pol2:
        p2 = os.path.join(WORK, pol2)
        g2 = np.load(os.path.join(p2, "val_ll_games.npy"))
        src["own2"] = (g2, center(np.load(os.path.join(p2, "val_ll.npy"))), center(np.load(os.path.join(p2, "test_ll.npy"))))
        src["opp2"] = (g2, center(np.load(os.path.join(p2, "val_ll_opp.npy"))),
                       center(np.load(os.path.join(p2, "test_ll_opp.npy"))))
    nd = os.path.join(WORK, "oppid_nn")                              # 對手辨識，競賽一的嵌入模型（oppid_nn_feat.py）
    if os.path.isdir(nd):
        for f in sorted(os.listdir(nd)):
            if f.startswith("val_logp_") and os.path.exists(os.path.join(nd, f.replace("val_", "test_", 1))):
                tag = f[len("val_logp_"):-4]
                src["nn_" + tag] = (np.load(os.path.join(nd, "val_games.npy")), np.load(os.path.join(nd, f)),
                                    np.load(os.path.join(nd, f.replace("val_", "test_", 1))))
    od = os.path.join(WORK, "oppid")                                 # 對手辨識（oppid.py）
    if os.path.exists(os.path.join(od, "val_logp.npy")):
        src["oppid"] = (np.load(os.path.join(od, "val_games.npy")), np.load(os.path.join(od, "val_logp.npy")),
                        np.load(os.path.join(od, "test_logp.npy")))
    if os.path.exists(os.path.join(od, "val_logp_x.npy")):          # 驗證題候選排除驗證玩家的版本
        src["oppidx"] = (np.load(os.path.join(od, "val_games.npy")), np.load(os.path.join(od, "val_logp_x.npy")),
                         np.load(os.path.join(od, "test_logp_x.npy")))
    if os.path.exists(os.path.join(kd, "val_game_logp.npy")):
        src["kata"] = (np.load(os.path.join(kd, "val_games.npy")), np.load(os.path.join(kd, "val_game_logp.npy")),
                       np.load(os.path.join(kd, "test_game_logp.npy")))
    # 讓子 × 執色：用訓練玩家的次數表算 log P(等級 | hd, color)，當成每盤的一個來源
    from common import K, split_players
    rank, hd, col = data["rank"], data["hd"], data["color"]
    trm = ~split_players(rank, data["player"]) & (hd <= 1)
    tab = np.zeros((2, 2, K))
    np.add.at(tab, (hd[trm], col[trm], rank[trm]), 1)
    tab = np.log(tab / tab.sum(2, keepdims=True))
    allv = np.flatnonzero(hd <= 1)
    src["hdc"] = (allv, tab[hd[allv], col[allv]], tab[np.minimum(data["t_hd"], 1), data["t_color"]])
    return src


def common_games(src, names, restrict=None):
    common = src[names[0]][0]
    if restrict:
        common = np.intersect1d(common, src[restrict][0])
    for n in names[1:]:
        common = np.intersect1d(common, src[n][0])
    return common


def run_combos(data, src, args):
    best = None
    for combo in args.combos.split(","):
        names = combo.split("+")
        common = common_games(src, names, args.restrict)   # restrict：所有組合限制在同一批棋局，才能公平比較
        sv = [src[n][1][np.searchsorted(src[n][0], common)] for n in names]
        st = [src[n][2] for n in names]
        s, p = run_cl(data, common, sv, st, combo)
        if best is None or s > best[0]:
            best = (s, combo, p)
    print("best", best[1], round(best[0], 4))
    write_sub(data["q_ids"], best[2], args.out or f"submission_{args.pol}_s3.csv")


if __name__ == "__main__":
    main()
