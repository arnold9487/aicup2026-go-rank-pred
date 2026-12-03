"""評分、題目模擬、彙整與決策。"""
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, "work")
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
K = len(RANKS)
INV_E = 1 / math.e
QUESTION_SIZES = (5, 10, 15, 20)

# GAIN[t, p] = 正解 t、預測 p 時得到的分數
GAIN = np.zeros((K, K))
for _t in range(K):
    for _p in range(K):
        GAIN[_t, _p] = 1.0 if _t == _p else (INV_E if abs(_t - _p) == 1 else 0.0)


def score(y_true, y_pred):
    return float(GAIN[np.asarray(y_true), np.asarray(y_pred)].mean())


def decide(probs):
    """選期望得分最高的等級：E[score | 預測 p] = sum_t P(t) * GAIN[t, p]。"""
    return np.argmax(probs @ GAIN, axis=-1)


def load_data():
    return np.load(os.path.join(WORK, "data.npz"))


def split_players(rank, player, val_frac=0.1, seed=0):
    """按玩家切分，每個等級各抽 val_frac 的玩家當驗證。回傳每盤是否屬於驗證集。"""
    rng = np.random.default_rng(seed)
    n_players = player.max() + 1
    p_rank = np.zeros(n_players, np.int64)
    p_rank[player] = rank
    is_val_player = np.zeros(n_players, bool)
    for r in range(K):
        ps = np.flatnonzero(p_rank == r)
        rng.shuffle(ps)
        is_val_player[ps[: max(1, int(round(len(ps) * val_frac)))]] = True
    return is_val_player[player]


def make_questions(game_idx, rank, player, color, n_per_size=1000, seed=0):
    """仿照測試集出題：同玩家、同執色、5/10/15/20 盤，等級均勻。

    只從 game_idx（例如驗證集且讓子 <= 1 的棋局）中抽。回傳 list of (rank, games array)。
    """
    rng = np.random.default_rng(seed)
    groups = {}
    for g in game_idx:
        groups.setdefault((player[g], color[g]), []).append(g)
    by_rank = [[] for _ in range(K)]
    for (p, c), gs in groups.items():
        by_rank[rank[gs[0]]].append(np.asarray(gs))
    questions = []
    for n in QUESTION_SIZES:
        for i in range(n_per_size):
            r = i % K
            cands = [gs for gs in by_rank[r] if len(gs) >= n]
            gs = cands[rng.integers(len(cands))]
            questions.append((r, n, rng.choice(gs, n, replace=False)))
    return questions


def aggregate(game_logp, alpha=1.0):
    """把同一題各盤的 log 機率相加（乘上 alpha 做校準），回傳整題機率。"""
    s = alpha * game_logp.sum(axis=0)
    s = s - s.max()
    p = np.exp(s)
    return p / p.sum()


def eval_questions(logp, questions, alphas=(0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)):
    """logp：每盤（全域 index）的 log 機率。回傳各 alpha 的整體與分盤數分數。"""
    out = {}
    for a in alphas:
        res = {n: [] for n in QUESTION_SIZES}
        for r, n, gs in questions:
            p = aggregate(logp[gs], a)
            res[n].append(GAIN[r, decide(p)])
        out[a] = {"all": float(np.mean(sum(res.values(), []))),
                  **{n: float(np.mean(v)) for n, v in res.items()}}
    return out
