"""報告用分析數據：消融（逐步加入來源）、最終模型的驗證混淆矩陣、成功 / 失敗例子。

全部在驗證玩家上、誠實協定、按玩家兩折（同 stage2.run_cl）。所有組合用同一批棋局與同一批題目，才能公平比較。
輸出 report/fig_data.npz、report/ablation.json。用法：python report/fig_data.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import numpy as np

from common import GAIN, K, decide, load_data, make_questions
from stage2 import SIZES, cl_scores, fit_cl
from stage3 import common_games, load_sources

FINAL = "own+opp+kata+oppidx+nn_ea11_colo+nn_ea11_allo+gg_j".split("+")
STEPS = [("自己的手", ["own"]), ("+對手的手", ["own", "opp"]), ("+KataGo", ["own", "opp", "kata"]),
         ("+開局比對", ["own", "opp", "kata", "oppidx"]),
         ("+嵌入辨識", ["own", "opp", "kata", "oppidx", "nn_ea11_colo", "nn_ea11_allo"]),
         ("+單盤GBM", FINAL)]


def oof(data, va, srcs):
    rank, player, color = data["rank"], data["player"], data["color"]
    pos = {g: i for i, g in enumerate(va)}
    ups = np.unique(player[va])
    half = dict(zip(ups, np.random.default_rng(1).integers(0, 2, len(ups))))
    vh = np.array([half[p] for p in player[va]])
    Y, N, P, G = [], [], [], []
    for h in (0, 1):
        qf = make_questions(va[vh != h], rank, player, color, n_per_size=3000, seed=10 + h)
        qe = make_questions(va[vh == h], rank, player, color, n_per_size=1000, seed=20 + h)
        def build(qs):
            S = np.stack([np.stack([s[[pos[g] for g in gs]].sum(0) for s in srcs]) for _, _, gs in qs])
            return S, np.array([r for r, _, _ in qs]), np.array([SIZES.index(n) for _, n, _ in qs])
        Sf, yf, nf = build(qf); Se, ye, ne = build(qe)
        th = fit_cl(Sf, yf, nf, len(srcs))
        z = cl_scores(th, Se, ne, len(srcs))
        p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        Y.append(ye); N.append(ne); P.append(p); G += [player[gs[0]] for _, _, gs in qe]
    return np.concatenate(Y), np.concatenate(N), np.concatenate(P), np.array(G)


def main():
    data = load_data()
    src = load_sources(data, "pol_v2")
    va = common_games(src, FINAL)
    res, probs = {}, {}
    for name, names in STEPS:
        sv = [src[n][1][np.searchsorted(src[n][0], va)] for n in names]
        y, ne, p, pl = oof(data, va, sv)
        sc = GAIN[y, decide(p)]
        res[name] = {"all": round(float(sc.mean()), 4), **{str(SIZES[i]): round(float(sc[ne == i].mean()), 4) for i in range(4)}}
        probs[name] = p
        print(name, res[name], flush=True)
    json.dump(res, open(os.path.join(HERE, "ablation.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    np.savez(os.path.join(HERE, "fig_data.npz"), y=y, ne=ne, p_final=probs[STEPS[-1][0]],
             p_ownopp=probs["+對手的手"], p_kata=probs["+KataGo"])


if __name__ == "__main__":
    main()
