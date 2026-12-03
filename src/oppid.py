"""對手辨識：每盤的對手很可能是訓練集裡有等級標籤的玩家。

用開局落點（對手前 T 手，逐手的落點分布，naive Bayes）把每盤的對手和所有訓練玩家比對，
得到對手是誰的後驗機率，再換成「對手等級」的機率分布，當成 stage3 的每盤來源（名稱 oppid）。
驗證時把該盤的玩家本人從候選中排除。輸出 work/oppid/{val,test}_logp.npy、val_games.npy。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from common import K, WORK, load_data, split_players

VALX = os.environ.get("VALX") == "1"
T = 20
A = 5.0


def side_moves(moves, offsets, games, c):
    """每盤顏色 c[i] 那一方的前 T 手落點（不足補 361）。"""
    F = np.full((len(games), T), 361, np.int64)
    for i, g in enumerate(games):
        s = moves[offsets[g]:offsets[g + 1]]
        s = (s[(s >> 9) == c[i]][:T] & 511).astype(np.int64)
        F[i, :len(s)] = np.minimum(s, 361)
    return F


def main():
    d = load_data()
    rank, pl, col, hd = d["rank"], d["player"], d["color"], d["hd"]
    P = pl.max() + 1
    prank = np.zeros(P, int); prank[pl] = rank
    onehot = np.eye(K, dtype=np.float32)[prank]                     # (P, K)
    n_games = np.bincount(pl, minlength=P)
    vplayers = np.unique(pl[split_players(rank, pl)])   # VALX=1：驗證題的候選排除所有驗證玩家（模擬測試）
    out = os.path.join(WORK, "oppid"); os.makedirs(out, exist_ok=True)
    vg = np.load(os.path.join(WORK, "kata", "val_games.npy"))
    tg = np.arange(len(d["t_q"]))
    res = {"val": np.zeros((len(vg), K), np.float32), "test": np.zeros((len(tg), K), np.float32)}
    for c in (0, 1):                                                 # c = 對手的顏色
        g = np.flatnonzero((col == c) & (hd <= 1))
        F = side_moves(d["moves"], d["offsets"], g, np.full(len(g), c))
        C = np.zeros((P, T, 362), np.float32)
        for t in range(T):
            np.add.at(C[:, t], (pl[g], F[:, t]), 1)
        glob = C.sum(0) + 1; glob /= glob.sum(-1, keepdims=True)
        L = np.log((C + A * glob) / (C.sum(-1, keepdims=True) + A)) - np.log(glob)
        prior = np.log(np.maximum(C[:, 0].sum(-1), 0.5))             # 這個顏色下得多的玩家較常出現
        for name, games, mv, off, pc, self_p in (("val", vg, d["moves"], d["offsets"], col[vg], pl[vg]),
                                                 ("test", tg, d["t_moves"], d["t_offsets"], d["t_color"], None)):
            sel = np.flatnonzero(pc == 1 - c)                        # 玩家執另一色的棋局
            Fq = side_moves(mv, off, games[sel], np.full(len(sel), c))
            for a in range(0, len(sel), 2000):
                b = slice(a, a + 2000)
                s = np.tile(prior, (len(Fq[b]), 1)).astype(np.float32)
                for t in range(T):
                    s += L[:, t, Fq[b, t]].T
                if self_p is not None:
                    s[np.arange(s.shape[0]), self_p[sel[b]]] = -1e9
                    if VALX:
                        s[:, vplayers] = -1e9
                s -= s.max(1, keepdims=True)
                w = np.exp(s); w /= w.sum(1, keepdims=True)
                res[name][sel[b]] = np.log(w @ onehot + 1e-4)
        print("colour", c, "done", flush=True)
    np.save(os.path.join(out, "val_games.npy"), vg)
    sfx = "_x" if VALX else ""
    np.save(os.path.join(out, f"val_logp{sfx}.npy"), res["val"]); np.save(os.path.join(out, f"test_logp{sfx}.npy"), res["test"])
    y = rank[vg]; p = res["val"]
    print(f"val per-game: acc {(p.argmax(1) == y).mean():.4f} within1 {(np.abs(p.argmax(1) - y) <= 1).mean():.4f}")


if __name__ == "__main__":
    main()
