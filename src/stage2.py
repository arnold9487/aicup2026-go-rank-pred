"""第二層：用落子模型的 10 維 log 似然 + 手工特徵，訓練校準過的等級分類器。

只用驗證玩家（落子模型沒看過的人）的棋局訓練，按玩家分 5 折交叉驗證取得 out-of-fold 預測，
再在相同的模擬題上計分。最後用全部驗證玩家訓練一次，套用到測試集。

用法：
  python stage2.py --pol pol_v1 --compute     # 先用 GPU 算驗證與測試棋局的 log 似然
  python stage2.py --pol pol_v1               # 訓練第二層並輸出提交檔
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from common import GAIN, K, WORK, aggregate, decide, load_data, make_questions, split_players
from gbm import write_sub


def compute_opp(pol, P):
    """對手的手在 10 個等級輸出下的似然：把執色反過來建 Boards 即可。"""
    import torch
    from train_cnn import Boards
    from train_policy import PolicyNet, game_loglik
    dev = "cuda"
    out_dir = os.path.join(WORK, pol)
    cfg = json.load(open(os.path.join(out_dir, "args.json")))
    model = PolicyNet(cfg["c"], cfg["blocks"]).to(dev).to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(os.path.join(out_dir, "model.pt"), map_location=dev))
    data = load_data()
    cap = np.load(os.path.join(WORK, "captures.npz"))
    va = np.load(os.path.join(out_dir, "val_ll_games.npy"))
    tb = Boards(data["t_moves"], data["t_offsets"], cap["t_removed_at"], data["t_hd"], 1 - data["t_color"], dev)
    np.save(os.path.join(out_dir, "test_ll_opp.npy"), game_loglik(model, tb, np.arange(len(data["t_q"])), P=P))
    del tb
    b = Boards(data["moves"], data["offsets"], cap["removed_at"], data["hd"], 1 - data["color"], dev)
    np.save(os.path.join(out_dir, "val_ll_opp.npy"), game_loglik(model, b, va, P=P))
    print("opp done", flush=True)


def compute(pol, P):
    import torch
    from train_cnn import Boards
    from train_policy import PolicyNet, game_loglik
    dev = "cuda"
    out_dir = os.path.join(WORK, pol)
    cfg = json.load(open(os.path.join(out_dir, "args.json")))
    model = PolicyNet(cfg["c"], cfg["blocks"]).to(dev).to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(os.path.join(out_dir, "model.pt"), map_location=dev))
    data = load_data()
    cap = np.load(os.path.join(WORK, "captures.npz"))
    rank, player, hd = data["rank"], data["player"], data["hd"]
    va = np.flatnonzero(split_players(rank, player) & (hd <= 1))
    t0 = time.time()
    tb = Boards(data["t_moves"], data["t_offsets"], cap["t_removed_at"], data["t_hd"], data["t_color"], dev)
    np.save(os.path.join(out_dir, "test_ll.npy"), game_loglik(model, tb, np.arange(len(data["t_q"])), P=P))
    print(f"test done {time.time() - t0:.0f}s", flush=True)
    del tb
    b = Boards(data["moves"], data["offsets"], cap["removed_at"], hd, data["color"], dev)
    np.save(os.path.join(out_dir, "val_ll.npy"), game_loglik(model, b, va, P=P))
    np.save(os.path.join(out_dir, "val_ll_games.npy"), va)
    print(f"val done {time.time() - t0:.0f}s", flush=True)


def ll_features(ll):
    """10 維平均 log 似然 → 去掉共同水準後的相對值、最大者位置、加權平均等級。"""
    c = ll - ll.mean(1, keepdims=True)
    p = np.exp(c * 30)
    p /= p.sum(1, keepdims=True)
    exp_rank = (p * np.arange(K)).sum(1, keepdims=True)
    return np.concatenate([c, ll.mean(1, keepdims=True), exp_rank, c.argmax(1)[:, None]], 1)


def clf():
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                                          min_samples_leaf=100, l2_regularization=1.0, random_state=0)


SIZES = (5, 10, 15, 20)


def cl_scores(theta, S, nidx, n_src):
    """條件 logit：score_r = sum_s w[n, s] * S[q, s, r] + b_r。"""
    w = theta[:4 * n_src].reshape(4, n_src)
    b = np.concatenate([[0.0], theta[4 * n_src:]])
    return np.einsum("qsr,qs->qr", S, w[nidx]) + b


def fit_cl(S, y, nidx, n_src, l2=float(os.environ.get("CL_L2", "1e-5"))):
    from scipy.optimize import minimize

    def f(theta):
        z = cl_scores(theta, S, nidx, n_src)
        z = z - z.max(1, keepdims=True)
        lse = np.log(np.exp(z).sum(1))
        return -(z[np.arange(len(y)), y] - lse).mean() + l2 * (theta ** 2).sum()

    theta0 = np.concatenate([np.full(4 * n_src, 0.1), np.zeros(K - 1)])
    return minimize(f, theta0, method="L-BFGS-B").x


def balanced_decide(p, slack=0):
    """假設各等級題數相同：在「每個等級最多 n/K + slack 題」的限制下，最大化期望得分總和。"""
    from scipy.optimize import linear_sum_assignment
    n = len(p)
    cap = -(-n // K) + slack
    E = p @ GAIN
    r, c = linear_sum_assignment(-np.repeat(E, cap, axis=1))
    out = np.empty(n, int)
    out[r] = c // cap
    return out


def run_cl(data, va, sources_v, sources_t, label):
    """sources_v / sources_t：list of 每盤 (n_games, K) 特徵（驗證 / 測試）。按玩家兩折擬合與計分。"""
    rank, player, color = data["rank"], data["player"], data["color"]
    pos = {g: i for i, g in enumerate(va)}
    n_src = len(sources_v)
    ups = np.unique(player[va])
    half = dict(zip(ups, np.random.default_rng(1).integers(0, 2, len(ups))))
    vh = np.array([half[p] for p in player[va]])
    total = []
    for h in (0, 1):
        fit_g, ev_g = va[vh != h], va[vh == h]
        qf = make_questions(fit_g, rank, player, color, n_per_size=3000, seed=10 + h)
        qe = make_questions(ev_g, rank, player, color, n_per_size=1000, seed=20 + h)
        def build(qs):
            S = np.stack([np.stack([src[[pos[g] for g in gs]].sum(0) for src in sources_v]) for _, _, gs in qs])
            return S, np.array([r for r, _, _ in qs]), np.array([SIZES.index(n) for _, n, _ in qs])
        Sf, yf, nf = build(qf)
        Se, ye, ne = build(qe)
        th = fit_cl(Sf, yf, nf, n_src)
        z = cl_scores(th, Se, ne, n_src)
        p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        sc = GAIN[ye, decide(p)]
        total.append((sc, ne, decide(p)))
        # 平衡分配：整折 4000 題一起、以及模擬測試集規模（每 400 題一組）
        bal_all = GAIN[ye, balanced_decide(p)].mean()
        perm = np.random.default_rng(5).permutation(len(ye))
        b400 = np.concatenate([GAIN[ye[ix], balanced_decide(p[ix], slack=s)] for s in (0,)
                               for ix in np.array_split(perm, len(ye) // 400)]).mean()
        b400s = np.concatenate([GAIN[ye[ix], balanced_decide(p[ix], slack=8)]
                                for ix in np.array_split(perm, len(ye) // 400)]).mean()
        print(f"   fold {h}: plain {sc.mean():.4f} | balanced all {bal_all:.4f} | per-400 {b400:.4f} | per-400 slack8 {b400s:.4f}")
    sc = np.concatenate([t[0] for t in total]); ne = np.concatenate([t[1] for t in total])
    pred = np.concatenate([t[2] for t in total])
    print(f"[CL {label}] all {sc.mean():.4f}",
          {SIZES[i]: round(float(sc[ne == i].mean()), 4) for i in range(4)},
          "val pred dist", np.bincount(pred, minlength=K).tolist(), flush=True)
    # 用全部驗證玩家擬合，套到測試集
    qa = make_questions(va, rank, player, color, n_per_size=4000, seed=30)
    S = np.stack([np.stack([src[[pos[g] for g in gs]].sum(0) for src in sources_v]) for _, _, gs in qa])
    th = fit_cl(S, np.array([r for r, _, _ in qa]), np.array([SIZES.index(n) for _, n, _ in qa]), n_src)
    tq = data["t_q"]
    groups = [np.flatnonzero(tq == qi) for qi in range(len(data["q_ids"]))]
    St = np.stack([np.stack([src[g].sum(0) for src in sources_t]) for g in groups])
    nt = np.array([SIZES.index(len(g)) for g in groups])
    z = cl_scores(th, St, nt, n_src)
    p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    print(f"   test pred dist {np.bincount(decide(p), minlength=K).tolist()}  weights {th[:4 * n_src].round(3).tolist()}")
    return sc.mean(), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pol", default="pol_v1")
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--compute_opp", action="store_true")
    ap.add_argument("--P", type=int, default=None, help="每盤取幾手；預設全部")
    ap.add_argument("--gbm2", action="store_true", help="也跑 GBM 版第二層（較差，留作對照）")
    args = ap.parse_args()
    if args.compute_opp:
        compute_opp(args.pol, args.P)
        return
    if args.compute:
        compute(args.pol, args.P)
        return

    out_dir = os.path.join(WORK, args.pol)
    data = load_data()
    rank, player, color = data["rank"], data["player"], data["color"]
    va = np.load(os.path.join(out_dir, "val_ll_games.npy"))
    ll = np.load(os.path.join(out_dir, "val_ll.npy"))
    tll = np.load(os.path.join(out_dir, "test_ll.npy"))
    H = np.load(os.path.join(WORK, "features.npz"))
    # GBM-A（用 90% 玩家訓練）對驗證玩家與測試棋局的每盤預測
    ga_games = np.load(os.path.join(WORK, "gbm", "val_games.npy"))
    assert np.array_equal(ga_games, va), "GBM-A 與落子模型的驗證棋局不一致"
    ga_v = np.load(os.path.join(WORK, "gbm", "val_game_logp_A.npy"))
    ga_t = np.load(os.path.join(WORK, "gbm", "test_game_logp_A.npy"))
    llc_v = ll - ll.mean(1, keepdims=True)
    llc_t = tll - tll.mean(1, keepdims=True)
    res = {
        "A": run_cl(data, va, [ga_v], [ga_t], "gbmA only"),
        "L": run_cl(data, va, [llc_v], [llc_t], "ll only"),
        "AL": run_cl(data, va, [ga_v, llc_v], [ga_t, llc_t], "gbmA + ll"),
    }
    if os.path.exists(os.path.join(out_dir, "val_ll_opp.npy")):
        lo, tlo = np.load(os.path.join(out_dir, "val_ll_opp.npy")), np.load(os.path.join(out_dir, "test_ll_opp.npy"))
        lo_v, lo_t = lo - lo.mean(1, keepdims=True), tlo - tlo.mean(1, keepdims=True)
        res["O"] = run_cl(data, va, [lo_v], [lo_t], "opp ll only")
        res["LO"] = run_cl(data, va, [llc_v, lo_v], [llc_t, lo_t], "ll + opp ll")
    best = max(res, key=lambda k: res[k][0])
    print("best CL:", best, round(res[best][0], 4))
    write_sub(data["q_ids"], res[best][1], f"submission_{args.pol}_cl.csv")
    if not args.gbm2:
        return

    sets = {
        "gbmA": (ga_v, ga_t),
        "gbmA+ll": (np.concatenate([ga_v, ll_features(ll)], 1),
                    np.concatenate([ga_t, ll_features(tll)], 1)),
        "hand": (H["train"][va], H["test"]),
        "ll": (ll_features(ll), ll_features(tll)),
        "ll+hand": (np.concatenate([ll_features(ll), H["train"][va]], 1),
                    np.concatenate([ll_features(tll), H["test"]], 1)),
    }
    questions = make_questions(va, rank, player, color, n_per_size=1000)
    vy = np.array([r for r, _, _ in questions])
    vn = np.array([n for _, n, _ in questions])
    pos = {g: i for i, g in enumerate(va)}

    # 按玩家分 5 折
    rng = np.random.default_rng(0)
    ups = np.unique(player[va])
    fold_of = dict(zip(ups, rng.integers(0, 5, len(ups))))
    fold = np.array([fold_of[p] for p in player[va]])
    y = rank[va]

    best = None
    for name, (X, Xt) in sets.items():
        oof = np.zeros((len(va), K), np.float32)
        for f in range(5):
            m = fold == f
            c = clf().fit(X[~m], y[~m])
            oof[m] = np.log(np.clip(c.predict_proba(X[m]), 1e-6, 1))
        acc = (oof.argmax(1) == y).mean()
        lines = []
        for a in (0.2, 0.3, 0.5, 0.7, 1.0):
            pv = np.stack([aggregate(oof[[pos[g] for g in gs]], a) for _, _, gs in questions])
            sc = GAIN[vy, decide(pv)]
            lines.append((sc.mean(), a, {n: round(float(sc[vn == n].mean()), 4) for n in (5, 10, 15, 20)}))
        s, a, per = max(lines)
        print(f"[{name}] game acc {acc:.4f} | best alpha {a}: all {s:.4f} {per}", flush=True)
        if best is None or s > best[0]:
            best = (s, name, a)

    s, name, a = best
    print(f"best set {name} alpha {a} score {s:.4f}; fitting on all val players for test", flush=True)
    X, Xt = sets[name]
    c = clf().fit(X, y)
    tlogp = np.log(np.clip(c.predict_proba(Xt), 1e-6, 1))
    tq, q_ids = data["t_q"], data["q_ids"]
    pt = np.stack([aggregate(tlogp[tq == qi], a) for qi in range(len(q_ids))])
    np.save(os.path.join(out_dir, "test_proba_stage2.npy"), pt)
    write_sub(q_ids, pt, f"submission_{args.pol}_stage2.csv")


if __name__ == "__main__":
    main()
