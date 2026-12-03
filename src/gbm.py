"""手工特徵 + 梯度提升樹（CPU）。比較兩種整合方式：

A. 單盤模型：每盤各自預測，同題各盤 log 機率相加（乘 alpha）。
B. 整題模型：用一題內各盤特徵的平均與標準差直接訓練；訓練題隨機抽 5-20 盤。
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from common import (K, RANKS, ROOT, WORK, GAIN, aggregate, decide, eval_questions,
                    load_data, make_questions, split_players)


def question_matrix(feat, groups):
    """groups：list of 盤 index 陣列。回傳 [平均, 標準差, 盤數]。"""
    out = np.empty((len(groups), feat.shape[1] * 2 + 1), np.float32)
    for i, g in enumerate(groups):
        f = feat[g]
        out[i, :feat.shape[1]] = f.mean(0)
        out[i, feat.shape[1]:-1] = f.std(0)
        out[i, -1] = len(g)
    return out


def sample_train_questions(games, rank, player, color, n, rng, kmin=5, kmax=20):
    """從訓練玩家隨機抽題：等級均勻、同玩家同執色、盤數 kmin..kmax 隨機。"""
    groups = {}
    for g in games:
        groups.setdefault((player[g], color[g]), []).append(g)
    by_rank = [[] for _ in range(K)]
    for gs in groups.values():
        if len(gs) >= kmin:
            by_rank[rank[gs[0]]].append(np.asarray(gs))
    qs, ys = [], []
    for i in range(n):
        r = i % K
        gs = by_rank[r][rng.integers(len(by_rank[r]))]
        k = int(rng.integers(kmin, min(kmax, len(gs)) + 1))
        qs.append(rng.choice(gs, k, replace=False))
        ys.append(r)
    return qs, np.asarray(ys)


def make_clf(iters):
    return HistGradientBoostingClassifier(
        max_iter=iters, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=200,
        l2_regularization=1.0, early_stopping=False, random_state=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--nq", type=int, default=200000)
    ap.add_argument("--skip_a", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    data = load_data()
    F = np.load(os.path.join(WORK, "features.npz"))
    X, Xt = F["train"], F["test"]
    rank, player, color, hd = data["rank"], data["player"], data["color"], data["hd"]
    is_val = split_players(rank, player)
    usable = hd <= 1
    tr = np.flatnonzero(usable & ~is_val)
    va = np.flatnonzero(usable & is_val)
    questions = make_questions(va, rank, player, color, n_per_size=1000)
    out_dir = os.path.join(WORK, "gbm")
    os.makedirs(out_dir, exist_ok=True)

    # ---- A. 單盤模型 ----
    if not args.skip_a:
        n_p = np.bincount(player[tr], minlength=player.max() + 1)
        w = 1.0 / np.sqrt(n_p[player[tr]])
        for r in range(K):
            m = rank[tr] == r
            w[m] /= w[m].mean()
        clf = make_clf(args.iters).fit(X[tr], rank[tr], sample_weight=w)
        logp = np.zeros((len(rank), K), np.float32)
        logp[va] = np.log(np.clip(clf.predict_proba(X[va]), 1e-6, 1))
        acc = (logp[va].argmax(1) == rank[va]).mean()
        res = eval_questions(logp, questions, alphas=(0.1, 0.2, 0.3, 0.5, 0.7, 1.0))
        best = max(res, key=lambda a: res[a]["all"])
        print(f"[A per-game] {time.time() - t0:.0f}s game acc {acc:.4f} best alpha {best}:",
              {k: round(v, 4) for k, v in res[best].items()}, flush=True)
        alpha_a = best
        val_pa = np.stack([aggregate(logp[gs], alpha_a) for _, _, gs in questions])
        t_logp = np.log(np.clip(clf.predict_proba(Xt), 1e-6, 1))
        tq_ = data["t_q"]
        test_pa = np.stack([aggregate(t_logp[tq_ == qi], alpha_a) for qi in range(len(data["q_ids"]))])
        np.save(os.path.join(out_dir, "val_game_logp_A.npy"), logp[va])
        np.save(os.path.join(out_dir, "val_games.npy"), va)
        np.save(os.path.join(out_dir, "test_game_logp_A.npy"), t_logp)
        np.save(os.path.join(out_dir, "val_proba_A.npy"), val_pa)
        np.save(os.path.join(out_dir, "test_proba_A.npy"), test_pa)
        write_sub(data["q_ids"], test_pa, "submission_gbm_A.csv")

    # ---- B. 整題模型 ----
    rng = np.random.default_rng(1)
    qs, ys = sample_train_questions(tr, rank, player, color, args.nq, rng)
    Q = question_matrix(X, qs)
    print(f"built {len(qs)} train questions {time.time() - t0:.0f}s", flush=True)
    clf_b = make_clf(args.iters).fit(Q, ys)
    vq = question_matrix(X, [gs for _, _, gs in questions])
    vy = np.array([r for r, _, _ in questions])
    vn = np.array([n for _, n, _ in questions])
    pb = clf_b.predict_proba(vq)
    pred = decide(pb)
    sc = GAIN[vy, pred]
    print(f"[B question] {time.time() - t0:.0f}s all {sc.mean():.4f}",
          {n: round(float(sc[vn == n].mean()), 4) for n in (5, 10, 15, 20)},
          "top1", round(float((pb.argmax(1) == vy).mean()), 4), flush=True)
    np.save(os.path.join(out_dir, "val_proba_B.npy"), pb)

    # 測試集用 B 模型產生提交檔
    tq, q_ids = data["t_q"], data["q_ids"]
    tgroups = [np.flatnonzero(tq == qi) for qi in range(len(q_ids))]
    pt = clf_b.predict_proba(question_matrix(Xt, tgroups))
    np.save(os.path.join(out_dir, "test_proba_B.npy"), pt)
    write_sub(q_ids, pt, "submission_gbm_B.csv")

    # A + B 混合：log 機率加權平均
    if not args.skip_a:
        for wa in (0.3, 0.5, 0.7):
            pm = np.exp(wa * np.log(val_pa + 1e-9) + (1 - wa) * np.log(pb + 1e-9))
            sc = GAIN[vy, decide(pm)]
            print(f"[A+B wa={wa}] all {sc.mean():.4f}",
                  {n: round(float(sc[vn == n].mean()), 4) for n in (5, 10, 15, 20)}, flush=True)
        pm_t = np.exp(0.5 * np.log(test_pa + 1e-9) + 0.5 * np.log(pt + 1e-9))
        write_sub(q_ids, pm_t, "submission_gbm_AB.csv")


def write_sub(q_ids, proba, fname):
    preds = [RANKS[i] for i in decide(proba)]
    # 候選檔放 candidates/，選定要上傳的再用 promote.py 編號成 subNN.csv
    sub = os.path.join(ROOT, "submissions", "candidates")
    os.makedirs(sub, exist_ok=True)
    path = os.path.join(sub, fname)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("question_id,pred_rank\n")
        for q, p in zip(q_ids, preds):
            f.write(f"{q},{p}\n")
    print("wrote", fname, {r: preds.count(r) for r in RANKS}, flush=True)


if __name__ == "__main__":
    main()
