"""把 KataGo 分析結果（work/kata/<set>_NNN.npz）轉成每盤特徵，並訓練單盤 GBM。

特徵：自己 / 對手 × 三個階段（<50、50-150、>=150 手）× 落子品質統計。
輸出 work/kata/feat_<set>.npz：games, X；以及 GBM 對驗證與測試棋局的每盤 log 機率。

用法：python kata_feat.py            # 需要 test / val / train 的分析結果都已存在（train 可只有部分）
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from common import K, WORK, load_data

KD = os.path.join(WORK, "kata")
PHASES = ((0, 50), (50, 150), (150, 10 ** 6))


def game_feats(lead, wr, pol, prank, pmax, pcolor):
    L = len(pol)
    t = np.arange(L)
    white = t % 2 == 1
    sgn = np.where(white, -1.0, 1.0)
    gain = np.diff(lead) * sgn                      # 落子方的目數變化
    loss = np.clip(-gain, 0, 30)
    wloss = np.clip(-np.diff(wr) * sgn, 0, 1)       # 落子方的勝率損失
    lp = np.log(pol + 1e-4)
    lpm = np.log(pmax + 1e-4)
    mine = white == (pcolor == 1)
    out = []
    for side in (mine, ~mine):
        for a, b in PHASES + ((0, 10 ** 6),):
            m = side & (t >= a) & (t < b)
            if m.sum() < 3:
                out += [np.nan] * 12
                continue
            out += [lp[m].mean(), np.median(lp[m]), (prank[m] == 0).mean(), (prank[m] < 5).mean(),
                    (prank[m] >= 20).mean(), (lp[m] - lpm[m]).mean(), lpm[m].mean(),
                    loss[m].mean(), (loss[m] > 2).mean(), (loss[m] > 6).mean(), wloss[m].mean(),
                    (wloss[m] > 0.1).mean()]
    mover_lead = lead[:-1] * sgn
    out += [L, np.abs(lead).mean(), np.abs(lead[min(L, 100)]), np.abs(np.diff(lead)).mean(),
            (np.abs(wr - 0.5) < 0.4).mean(), np.where(mine, mover_lead, -mover_lead).mean(), pcolor]
    return out


def build(name, pcolor_all):
    files = sorted(glob.glob(os.path.join(KD, f"{name}_[0-9]*.npz")))
    G, X = [], []
    for f in files:
        k = np.load(f)
        off = k["offsets"]
        for i, g in enumerate(k["games"]):
            a, b = off[i], off[i + 1]
            X.append(game_feats(k["lead"][a + i:b + i + 1], k["winrate"][a + i:b + i + 1],
                                k["pol"][a:b], k["prank"][a:b], k["pmax"][a:b], pcolor_all[g]))
            G.append(g)
    return np.asarray(G), np.asarray(X, np.float32)


def main():
    d = load_data()
    sets = {}
    for name, col in (("test", d["t_color"]), ("val", d["color"]), ("train", d["color"])):
        sets[name] = build(name, col)
        print(name, sets[name][1].shape, flush=True)
        np.savez(os.path.join(KD, f"feat_{name}.npz"), games=sets[name][0], X=sets[name][1])
    gt, Xt = sets["train"]
    rank, player = d["rank"], d["player"]
    n_p = np.bincount(player[gt], minlength=player.max() + 1)
    w = 1.0 / np.sqrt(n_p[player[gt]])
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=100,
                                         l2_regularization=1.0, random_state=0).fit(Xt, rank[gt], sample_weight=w)
    gv, Xv = sets["val"]
    pv = clf.predict_proba(Xv)
    print("val game acc", (pv.argmax(1) == rank[gv]).mean(), flush=True)
    np.save(os.path.join(KD, "val_games.npy"), gv)
    np.save(os.path.join(KD, "val_game_logp.npy"), np.log(np.clip(pv, 1e-6, 1)))
    np.save(os.path.join(KD, "test_game_logp.npy"), np.log(np.clip(clf.predict_proba(sets["test"][1]), 1e-6, 1)))


if __name__ == "__main__":
    main()
