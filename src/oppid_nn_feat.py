"""把 oppid_nn.py 的前 50 名比對結果換成每盤「對手等級」的 log 分布，當 stage3 來源。

後驗：w_j ∝ exp(tau · sim_j) · n_j^beta（只取前 50 名；玩家棋局多的較常當對手），
等級分布 = Σ w_j onehot(rank_j)，再和均勻分布混合（eps）避免過度自信。
tau / beta / eps 用驗證棋局的單盤 logloss 選（按玩家切兩半交叉，避免自己調自己）。
輸出 work/oppid_nn/{val,test}_logp_{model}_{prof}.npy；stage3 來源名稱 nn_{model}_{prof}。
"""
import argparse
import itertools
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(os.path.dirname(HERE), "work")
K = 10


def dist(idx, sim, prank, n_g, tau, beta, eps, shift=None, frac=0.35):
    s = tau * sim + beta * np.log(n_g[idx])
    s -= s.max(1, keepdims=True)
    w = np.exp(s); w /= w.sum(1, keepdims=True)
    r = prank[idx]
    p = np.zeros((len(idx), K))
    for k in range(K):
        p[:, k] = (w * (r == k)).sum(1)
    if shift is not None:
        # 讓 1 子局：執黑的玩家平均比對手弱、執白的較強；整級位移太多，只位移一部分機率（frac，驗證上 0.3–0.4 最好）
        r2 = np.clip(r + shift[:, None], 0, K - 1)
        p2 = np.zeros_like(p)
        for k in range(K):
            p2[:, k] = (w * (r2 == k)).sum(1)
        p = (1 - frac) * p + frac * p2
    return np.log((1 - eps) * p + eps / K)


def conv(lp, a1, a2, a3):
    """等級差的核：對手等級 r' → 玩家等級 r 的機率 ∝ k(|r - r'|)，k = (1, a1, a2, a3)。比均勻平滑好很多。"""
    p = np.exp(lp)
    k = (1.0, a1, a2, a3)
    q = np.zeros_like(p)
    for dd in range(-3, 4):
        if k[abs(dd)] == 0:
            continue
        src = np.roll(p, dd, 1)
        if dd > 0:
            src[:, :dd] = 0
        if dd < 0:
            src[:, dd:] = 0
        q += k[abs(dd)] * src
    return q / q.sum(1, keepdims=True)


def conv_asym(lp, won, up1, dn1, up2, dn2):
    """依勝負的不對稱核：玩家贏了 → 玩家等級比對手高的機率較大（up），輸了則鏡像；勝負不明（won=0）用對稱平均。"""
    p = np.exp(lp)
    out = np.zeros_like(p)
    for sgn in (1, -1, 0):
        m = won == sgn
        if not m.any():
            continue
        if sgn == 0:
            k = {0: 1.0, 1: (up1 + dn1) / 2, -1: (up1 + dn1) / 2, 2: (up2 + dn2) / 2, -2: (up2 + dn2) / 2}
        else:
            k = {0: 1.0, sgn: up1, -sgn: dn1, 2 * sgn: up2, -2 * sgn: dn2}
        q = np.zeros((m.sum(), K))
        for dd, wt in k.items():          # 玩家等級 = 對手等級 + dd
            src = np.roll(p[m], dd, 1)
            if dd > 0:
                src[:, :dd] = 0
            if dd < 0:
                src[:, dd:] = 0
            q += wt * src
        out[m] = q / q.sum(1, keepdims=True)
    return out


ASYM = list(itertools.product((0.2, 0.3, 0.4, 0.55), (0.15, 0.2, 0.3, 0.4), (0.03, 0.08), (0.0, 0.03), (0.01,)))


def outcome(games, test):
    """KataGo 終局勝率（玩家視角）→ 1 贏 / -1 輸 / 0 不明。"""
    import glob
    fw = {}
    for f in sorted(glob.glob(os.path.join(WORK, "kata", ("test" if test else "val") + "_[0-9]*.npz"))):
        z = np.load(f); off = z["offsets"]; wr = z["winrate"]
        for i, g in enumerate(z["games"]):
            fw[int(g)] = wr[off[i + 1] + i]
    d = np.load(os.path.join(WORK, "data.npz"))
    col = d["t_color"] if test else d["color"]
    w = np.array([fw.get(int(g), 0.5) for g in games])
    pw = np.where(col[games] == 0, w, 1 - w)
    return np.where(pw > 0.9, 1, np.where(pw < 0.1, -1, 0))


TAUS = (10, 15, 20, 30)
BETAS = (0, 0.5)
KERN = list(itertools.product((0.1, 0.2, 0.3, 0.45), (0, 0.05, 0.1, 0.2), (0, 0.03, 0.08), (0.01, 0.03)))


def table(idx, sim, prank, n_g, shift):
    """所有參數組合的 log 分布：{(tau, beta, a1, a2, a3, eps): (N, K)}（generator，省記憶體）。"""
    for tau in TAUS:
        for beta in BETAS:
            base = dist(idx, sim, prank, n_g, tau, beta, 0.0, shift)
            for a1, a2, a3, eps in KERN:
                yield (tau, beta, a1, a2, a3, eps), np.log((1 - eps) * conv(base, a1, a2, a3) + eps / K)


def best_params(idx, sim, prank, n_g, shift, y, mask):
    best, bv = None, -1e9
    for k, lp in table(idx[mask], sim[mask], prank, n_g, shift[mask]):
        v = lp[np.arange(mask.sum()), y[mask]].mean()
        if v > bv:
            best, bv = k, v
    return best


def apply(idx, sim, prank, n_g, shift, par):
    tau, beta, a1, a2, a3, eps = par
    return np.log((1 - eps) * conv(dist(idx, sim, prank, n_g, tau, beta, 0.0, shift), a1, a2, a3) + eps / K)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="fb3")
    ap.add_argument("--outcome", action="store_true", help="另外輸出依勝負的不對稱核版本（來源名稱加 o）")
    args = ap.parse_args()
    d = np.load(os.path.join(WORK, "data.npz"))
    rank, pl = d["rank"], d["player"]
    P = pl.max() + 1
    prank = np.zeros(P, int); prank[pl] = rank
    n_g = np.bincount(pl, minlength=P).astype(float)
    od = os.path.join(WORK, "oppid_nn")
    V = np.load(os.path.join(od, f"{args.model}_val.npz")); T_ = np.load(os.path.join(od, f"{args.model}_test.npz"))
    vg = V["games"]; y = rank[vg]
    sh_v = np.where(d["hd"][vg] == 1, np.where(d["color"][vg] == 0, -1, 1), 0)
    sh_t = np.where(d["t_hd"] == 1, np.where(d["t_color"] == 0, -1, 1), 0)
    half = np.random.default_rng(0).integers(0, 2, P)[pl[vg]]
    for prof in ("all", "col"):
        vi, vs, ti, ts = V[f"idx_{prof}"], V[f"sim_{prof}"], T_[f"idx_{prof}"], T_[f"sim_{prof}"]
        oof = np.zeros((len(vg), K))
        for h in (0, 1):
            m = half == h
            par = best_params(vi, vs, prank, n_g, sh_v, y, ~m)
            oof[m] = apply(vi[m], vs[m], prank, n_g, sh_v[m], par)
            print(f"   [{prof}] half {h}: {par}", flush=True)
        par = best_params(vi, vs, prank, n_g, sh_v, y, np.ones(len(vg), bool))
        print(f"[{prof}] val per-game logloss {-oof[np.arange(len(vg)), y].mean():.4f}, acc {(oof.argmax(1) == y).mean():.3f}; params {par}", flush=True)
        np.save(os.path.join(od, f"val_logp_{args.model}_{prof}.npy"), oof.astype(np.float32))
        if args.outcome:
            wv, wt = outcome(vg, False), outcome(np.arange(len(sh_t)), True)
            tau, beta = par[0], par[1]
            bv = dist(vi, vs, prank, n_g, tau, beta, 0.0, sh_v); bt = dist(ti, ts, prank, n_g, tau, beta, 0.0, sh_t)
            def ll(k, m):
                q = conv_asym(bv[m], wv[m], *k[:4]); return np.log((1 - k[4]) * q + k[4] / K)[np.arange(m.sum()), y[m]].mean()
            oo = np.zeros((len(vg), K))
            for h in (0, 1):
                m = half == h
                kb = max(ASYM, key=lambda k: ll(k, ~m))
                oo[m] = np.log((1 - kb[4]) * conv_asym(bv[m], wv[m], *kb[:4]) + kb[4] / K)
            kb = max(ASYM, key=lambda k: ll(k, np.ones(len(vg), bool)))
            print(f"[{prof}] outcome kernel: val logloss {-oo[np.arange(len(vg)), y].mean():.4f} params {kb}", flush=True)
            np.save(os.path.join(od, f"val_logp_{args.model}_{prof}o.npy"), oo.astype(np.float32))
            np.save(os.path.join(od, f"test_logp_{args.model}_{prof}o.npy"),
                    np.log((1 - kb[4]) * conv_asym(bt, wt, *kb[:4]) + kb[4] / K).astype(np.float32))
        np.save(os.path.join(od, f"test_logp_{args.model}_{prof}.npy"), apply(ti, ts, prank, n_g, sh_t, par).astype(np.float32))
    np.save(os.path.join(od, "val_games.npy"), vg)


if __name__ == "__main__":
    main()
