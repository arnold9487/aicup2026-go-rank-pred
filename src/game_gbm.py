"""單盤 GBM：每手似然（分自己/對手、分階段）+ KataGo 特徵 → 該盤的等級機率。

用訓練玩家抽樣的棋局訓練，套到驗證與測試棋局；輸出每盤 log 機率給 stage3 當來源（名稱 gg）。
用法：python game_gbm.py --pol pol_v2
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from common import K, WORK, load_data

PH = ((0, 40), (40, 100), (100, 180), (180, 10 ** 6), (0, 10 ** 6))


def ll_feats(name, pol, pcolor_all):
    m = np.load(os.path.join(WORK, pol, f"moves_{name}.npz"))
    off, lp = m["offsets"], m["lp"].astype(np.float32)
    X = np.full((len(m["games"]), 2 * len(PH) * (K + 2)), np.nan, np.float32)
    for i, g in enumerate(m["games"]):
        a = lp[off[i]:off[i + 1]]
        t = np.arange(len(a))
        mine = (t % 2 == 1) == (pcolor_all[g] == 1)
        c = a - a.mean(1, keepdims=True)
        col = 0
        for side in (mine, ~mine):
            for lo, hi in PH:
                s = side & (t >= lo) & (t < hi)
                if s.sum() >= 3:
                    X[i, col:col + K] = c[s].mean(0)
                    X[i, col + K] = a[s].mean()
                    X[i, col + K + 1] = c[s].argmax(1).mean()
                col += K + 2
    return m["games"], X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pol", default="pol_v2")
    ap.add_argument("--iters", type=int, default=500)
    args = ap.parse_args()
    d = load_data()
    rank, player = d["rank"], d["player"]
    kd = os.path.join(WORK, "kata")
    sets = {}
    for name, col in (("train", d["color"]), ("val", d["color"]), ("test", d["t_color"])):
        g, X = ll_feats(name, args.pol, col)
        kf = np.load(os.path.join(kd, f"feat_{name}.npz"))
        assert np.array_equal(kf["games"], g)
        sets[name] = (g, X, kf["X"])
        print(name, X.shape, flush=True)
    gt, gv = sets["train"][0], sets["val"][0]
    n_p = np.bincount(player[gt], minlength=player.max() + 1)
    w = 1.0 / np.sqrt(n_p[player[gt]])
    out = os.path.join(WORK, args.pol)
    for tag, cols in (("ll", (1,)), ("llk", (1, 2))):
        f = lambda s: np.concatenate([sets[s][c] for c in cols], 1)
        clf = HistGradientBoostingClassifier(max_iter=args.iters, learning_rate=0.05, max_leaf_nodes=31,
                                             min_samples_leaf=100, l2_regularization=1.0, random_state=0)
        clf.fit(f("train"), rank[gt], sample_weight=w)
        ptr, pv = clf.predict_proba(f("train")), clf.predict_proba(f("val"))
        print(f"[{tag}] game acc train {(ptr.argmax(1) == rank[gt]).mean():.4f} val {(pv.argmax(1) == rank[gv]).mean():.4f}",
              flush=True)
        np.save(os.path.join(out, f"gg_{tag}_val.npy"), np.log(np.clip(pv, 1e-6, 1)))
        np.save(os.path.join(out, f"gg_{tag}_test.npy"), np.log(np.clip(clf.predict_proba(f("test")), 1e-6, 1)))


if __name__ == "__main__":
    main()
