"""單盤 GBM（合併版）：分階段落子似然 + KataGo 特徵 + 對手辨識特徵 → 該盤的等級機率。

對手辨識特徵（oppid_nn.py --trk 的結果）：相似度加權的對手等級分布（含讓子位移）、最高相似度、
第 1 與第 2 名的差、前 5 名平均。訓練用 KataGo 分析過的訓練玩家棋局（比對時已排除該盤玩家本人）。
輸出 work/<pol>/gg_j_{val,test}.npy，stage3 來源名稱 gg_j。
用法：python game_gbm2.py --pol pol_v2 --tag ens8c
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from common import K, WORK, load_data
from game_gbm import ll_feats
from oppid_nn_feat import dist


def opp_feats(z, games, prank, n_g, shift):
    I, S = z["idx_col"], z["sim_col"]
    assert np.array_equal(z["games"], games)
    out = [np.exp(dist(I, S, prank, n_g, tau, 0.5, 0.0, shift)) for tau in (10, 30)]
    out.append(np.stack([S[:, 0], S[:, 0] - S[:, 1], S[:, :5].mean(1), prank[I[:, 0]]], 1))
    return np.concatenate(out, 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pol", default="pol_v2")
    ap.add_argument("--tag", default="ens8c")
    ap.add_argument("--iters", type=int, default=600)
    args = ap.parse_args()
    d = load_data()
    rank, player = d["rank"], d["player"]
    P = player.max() + 1
    prank = np.zeros(P, int); prank[player] = rank
    n_g = np.bincount(player, minlength=P).astype(float)
    kd, od = os.path.join(WORK, "kata"), os.path.join(WORK, "oppid_nn")
    sets = {}
    for name, oname, col, hd in (("train", "trk", d["color"], d["hd"]), ("val", "val", d["color"], d["hd"]),
                                 ("test", "test", d["t_color"], d["t_hd"])):
        g, X = ll_feats(name, args.pol, col)
        kf = np.load(os.path.join(kd, f"feat_{name}.npz"))
        assert np.array_equal(kf["games"], g)
        z = np.load(os.path.join(od, f"{args.tag}_{oname}.npz"))
        order = np.argsort(g)
        inv = np.empty_like(order); inv[order] = np.arange(len(g))
        zg = z["games"]
        pos = np.searchsorted(zg, g)
        assert np.array_equal(zg[pos], g)
        zz = {"games": g, "idx_col": z["idx_col"][pos], "sim_col": z["sim_col"][pos]}
        shift = np.where(hd[g] == 1, np.where(col[g] == 0, -1, 1), 0)
        sets[name] = (g, np.concatenate([X, kf["X"], opp_feats(zz, g, prank, n_g, shift)], 1))
        print(name, sets[name][1].shape, flush=True)
    gt, gv = sets["train"][0], sets["val"][0]
    w = 1.0 / np.sqrt(np.bincount(player[gt], minlength=P)[player[gt]])
    clf = HistGradientBoostingClassifier(max_iter=args.iters, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=100, l2_regularization=1.0, random_state=0)
    clf.fit(sets["train"][1], rank[gt], sample_weight=w)
    pv = clf.predict_proba(sets["val"][1])
    print(f"val game acc {(pv.argmax(1) == rank[gv]).mean():.4f} logloss {-np.log(pv[np.arange(len(gv)), rank[gv]]).mean():.4f}",
          flush=True)
    out = os.path.join(WORK, args.pol)
    np.save(os.path.join(out, "gg_j_val.npy"), np.log(np.clip(pv, 1e-6, 1)))
    np.save(os.path.join(out, "gg_j_test.npy"), np.log(np.clip(clf.predict_proba(sets["test"][1]), 1e-6, 1)))


if __name__ == "__main__":
    main()
