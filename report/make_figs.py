"""報告圖表。需先執行 report/fig_data.py。輸出 report/figs/fig*.png。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figs"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": ["DFKai-SB", "Times New Roman"], "font.size": 11, "axes.unicode_minus": False,
                     "figure.dpi": 200, "savefig.bbox": "tight"})
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
C1, C2, C3, GR = "#2a6fb0", "#d9822b", "#3a9a5b", "#888888"
GAIN = np.zeros((10, 10))
for i in range(10):
    for j in range(10):
        GAIN[i, j] = 1.0 if i == j else (np.exp(-1) if abs(i - j) == 1 else 0.0)


def save(name):
    plt.savefig(os.path.join(OUT, name)); plt.close()


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(9, 4.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
    def box(x, y, w, h, t, c="#eef3f9", ec=C1):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", fc=c, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9.5)
    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color="#444", lw=1))
    box(1, 26, 13, 9, "一題：同一玩家\n5–20 盤棋譜")
    rows = [("落子模型 v2（殘差 CNN）\n自己的手 / 對手的手的似然", 49, "own, opp"),
            ("KataGo b18 分析\n棋步品質特徵 → 單盤 GBM", 38, "kata"),
            ("開局比對（naive Bayes）\n對手前 20 手 → 對手是誰", 27, "oppidx"),
            ("風格嵌入對手辨識（14 個模型）\n→ 對手等級 → 等級差核", 16, "nn_colo, nn_allo"),
            ("合併單盤 GBM（247 維）", 5, "gg_j")]
    for t, y, s in rows:
        box(22, y, 30, 8, t, c="#fdf3e7" if "辨識" in t or "比對" in t else "#eef3f9",
            ec=C2 if "辨識" in t or "比對" in t else C1)
        arrow(15, 30.5, 21.5, y + 4)
        ax.text(53.5, y + 6.2, s, fontsize=8.5, va="center", color="#555", family="Times New Roman")
        arrow(53.5, y + 4, 63.5, 30.5)
    box(64.5, 23.5, 18.5, 14, "條件 logit\n各盤分數加總\n× 權重（依盤數）")
    arrow(83.5, 30.5, 85.5, 30.5)
    box(86, 25, 12.5, 11, "期望得分\n最大的等級")
    ax.text(37, 58, "第一層：每盤棋 → 7 個 10 維等級分數", ha="center", fontsize=10)
    ax.text(83, 45, "第二層：一題的多盤 → 一個等級", ha="center", fontsize=10)
    save("fig1_pipeline.png")


def fig_subs():
    names = [f"sub{i:02d}" for i in range(1, 14)]
    local = [0.417, 0.492, 0.650, 0.683, 0.693, 0.700, 0.725, 0.725, 0.750, 0.758, 0.764, 0.755, 0.760]
    pub = [0.4620, 0.4886, 0.6483, None, 0.6814, 0.6839, 0.7128, 0.6931, 0.7134, 0.7323, 0.7272, 0.7202, 0.7339]
    x = np.arange(13)
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.plot(x, local, "o-", c=C1, label="本地驗證")
    px = [i for i in x if pub[i] is not None]
    ax.plot(px, [pub[i] for i in px], "s-", c=C2, label="Public")
    ax.axhline(0.4631, ls=":", c=GR); ax.text(12.4, 0.468, "官方基準", fontsize=9, color=GR, ha="right")
    for i, t in ((2, "看對手的手"), (6, "對手辨識"), (7, "反向辨識（失敗）"), (10, "驗證偏差"), (12, "最終")):
        ax.annotate(t, (i, pub[i] if pub[i] else local[i]), (i, (pub[i] or local[i]) - 0.06), fontsize=9,
                    ha="center", arrowprops=dict(arrowstyle="-", color=GR, lw=0.6))
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, family="Times New Roman")
    ax.set_ylabel("分數"); ax.set_ylim(0.38, 0.8); ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    save("fig2_submissions.png")


def fig_ablation():
    ab = json.load(open(os.path.join(HERE, "ablation.json"), encoding="utf-8"))
    names = list(ab)
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    w = 0.16; x = np.arange(len(names))
    cols = ["#c6dbef", "#9ecae1", "#6baed6", "#3182bd"]
    for i, n in enumerate(("5", "10", "15", "20")):
        ax.bar(x + (i - 1.5) * w, [ab[k][n] for k in names], w, color=cols[i], label=f"{n} 盤")
    ax.plot(x, [ab[k]["all"] for k in names], "D-", c=C2, label="平均")
    for i, k in enumerate(names):
        ax.text(i, ab[k]["all"] + 0.025, f"{ab[k]['all']:.3f}", ha="center", fontsize=9, family="Times New Roman")
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0.4, 0.88); ax.set_ylabel("驗證分數")
    ax.legend(ncol=5, fontsize=9, loc="upper left"); ax.grid(axis="y", alpha=0.3)
    save("fig3_ablation.png")


def fig_confusion():
    d = np.load(os.path.join(HERE, "fig_data.npz"))
    y, p = d["y"], d["p_final"]
    pred = (p @ GAIN).argmax(1)
    M = np.zeros((10, 10))
    np.add.at(M, (y, pred), 1); M /= M.sum(1, keepdims=True)
    sc = GAIN[y, pred]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
    im = a1.imshow(M, cmap="Blues", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            if M[i, j] >= 0.05:
                a1.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7, family="Times New Roman",
                        color="white" if M[i, j] > 0.5 else "black")
    a1.set_xticks(range(10)); a1.set_xticklabels(RANKS, family="Times New Roman")
    a1.set_yticks(range(10)); a1.set_yticklabels(RANKS, family="Times New Roman")
    a1.set_xlabel("預測等級"); a1.set_ylabel("真實等級"); a1.set_title("(a) 混淆矩陣（列正規化）", fontsize=10)
    ne = d["ne"]
    for k, (n, c) in enumerate(zip((0, 3), ("#9ecae1", "#3182bd"))):
        a2.plot(range(10), [sc[(y == r) & (ne == n)].mean() for r in range(10)], "o-", c=c, label=f"{(5, 20)[k]} 盤")
    a2.plot(range(10), [sc[y == r].mean() for r in range(10)], "D-", c=C2, label="全部")
    a2.set_xticks(range(10)); a2.set_xticklabels(RANKS, family="Times New Roman"); a2.set_ylim(0.4, 1.0)
    a2.set_title("(b) 各等級的平均得分", fontsize=10); a2.legend(fontsize=9); a2.grid(alpha=0.3)
    save("fig4_confusion.png")


def pick_examples():
    d = np.load(os.path.join(HERE, "fig_data.npz"))
    y, ne, pf, po = d["y"], d["ne"], d["p_final"], d["p_ownopp"]
    df, do = (pf @ GAIN).argmax(1), (po @ GAIN).argmax(1)
    succ = np.flatnonzero((df == y) & (np.abs(do - y) >= 2) & (ne == 1) & (pf[np.arange(len(y)), y] > 0.5))
    fail = np.flatnonzero((np.abs(df - y) >= 2) & (ne == 3))
    return d, succ, fail


def fig_examples():
    d, succ, fail = pick_examples()
    y, pf, po = d["y"], d["p_final"], d["p_ownopp"]
    rng = np.random.default_rng(3)
    s = succ[rng.integers(len(succ))]
    f = fail[np.argmax(pf[fail].max(1))]           # 最有信心卻錯的一題
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, q, t in ((axs[0], s, "(a) 成功：10 盤題"), (axs[1], f, "(b) 失敗：20 盤題")):
        x = np.arange(10)
        ax.bar(x - 0.2, po[q], 0.4, color="#9ecae1", label="只用落子模型（自己+對手）")
        ax.bar(x + 0.2, pf[q], 0.4, color=C2, label="最終模型")
        ax.axvline(y[q], c="k", ls="--", lw=1); ax.text(y[q] + 0.1, 0.92, "真實等級", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(RANKS, family="Times New Roman"); ax.set_title(t, fontsize=10)
        ax.set_ylim(0, 1)
    axs[0].set_ylabel("機率"); axs[0].legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 0.88))
    save("fig5_examples.png")
    return dict(succ_true=RANKS[y[s]], succ_ownopp=RANKS[(po[s] @ GAIN).argmax()], succ_final=RANKS[(pf[s] @ GAIN).argmax()],
                fail_true=RANKS[y[f]], fail_final=RANKS[(pf[f] @ GAIN).argmax()], fail_conf=float(pf[f].max()),
                n_succ=len(succ), n_fail=len(fail))


def fig_hub():
    names = ["競賽一模型\n（未微調）", "id1\n（部分玩家微調）", "ens11c\n（11 模型組合）", "id1 + 映射\n修正", "ida1\n（全玩家微調）"]
    v = [10.0, 37.0, 24.0, 18.6, 10.0]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    b = ax.bar(range(5), v, color=[GR, "#d65f5f", "#d65f5f", "#e8a35c", C3])
    ax.axhline(10, ls="--", c="k", lw=0.8); ax.text(4.45, 38, "虛線：應有比例 10%（驗證玩家佔候選的比例）", fontsize=9, ha="right")
    for i, t in enumerate(v):
        ax.text(i, t + 0.8, f"{t:.1f}%", ha="center", family="Times New Roman")
    ax.set_xticks(range(5)); ax.set_xticklabels(names, fontsize=9.5); ax.set_ylabel("第一名是驗證玩家的比例")
    ax.set_ylim(0, 42)
    save("fig6_hub.png")


def fig_ngames():
    n = [5, 10, 20, 40]
    own, opp, oo = [0.513, 0.517, 0.522, 0.542], [0.596, 0.669, 0.722, 0.786], [0.628, 0.687, 0.726, 0.787]
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    ax.plot(n, own, "o-", c=C1, label="只看自己的手"); ax.plot(n, opp, "s-", c=C2, label="只看對手的手")
    ax.plot(n, oo, "D--", c=C3, label="自己 + 對手")
    ax.set_xticks(n); ax.set_xlabel("每題盤數"); ax.set_ylabel("驗證分數"); ax.legend(fontsize=9); ax.grid(alpha=0.3)
    save("fig7_ngames.png")


if __name__ == "__main__":
    fig_pipeline(); fig_subs(); fig_hub(); fig_ngames()
    if os.path.exists(os.path.join(HERE, "ablation.json")):
        fig_ablation(); fig_confusion(); print(fig_examples())
