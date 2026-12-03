"""對手辨識（神經網路版）：借用競賽一的風格嵌入模型（同隊、同一份訓練資料），
把每盤棋從「對手視角」算指紋，和 8,007 位訓練玩家的指紋比對，得到「對手是誰」→「對手等級」的分布。

步驟：
 1. 訓練集 100 萬盤，從玩家本人視角算嵌入 → 每位玩家的平均指紋（全部 / 執黑 / 執白）。
 2. 驗證棋局（kata val_games）與測試棋局，執色反過來 → 對手的嵌入。
 3. 存相似度最高的前 50 名（玩家 id、相似度），供後續轉成等級分布。驗證時排除玩家本人。
用法：python oppid_nn.py --model fb3
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
C1 = os.path.join(os.path.dirname(HERE), "comp1")   # 競賽一的模型程式（nn2/seqfeat/board）與權重，複製在本倉庫 comp1/
sys.path.insert(0, os.path.join(C1, "src"))          # 只 import nn2 / seqfeat / board（不含 common）

import numpy as np
import torch

from nn2 import SeqStyle, embed2
from seqfeat import SeqSampler

WMAP = False
KNN = 0
ROOT = os.path.dirname(HERE)
WORK = os.path.join(ROOT, "work")


class G:
    """SeqSampler 需要的欄位：moves(座標)、offsets、first、hd、color。"""
    def __init__(self, moves, offsets, hd, color):
        self.moves = (moves & 511).astype(np.int16)
        self.offsets = offsets.astype(np.int64)
        has = offsets[1:] > offsets[:-1]
        first = np.zeros(len(hd), np.int8)
        first[has] = (moves[offsets[:-1][has]] >> 9) & 1
        self.first, self.hd, self.color = first, hd.astype(np.int8), color.astype(np.int8)


def embed_model(name, d, tr, sets, out):
    own = os.path.join(WORK, "ident", f"{name}.pt")          # 本專案微調的辨識模型（train_ident.py）
    ck = torch.load(own if os.path.exists(own) else os.path.join(C1, "models", f"{name}_best.pt"),
                    map_location="cuda", weights_only=False)
    a = ck["args"]
    model = SeqStyle(a["d"], a["layers"], T=a["T"]).cuda()
    model.load_state_dict(ck["model"])
    pl, col = d["player"], d["color"]
    t0 = time.time()
    ef = os.path.join(out, f"{name}_train_emb.npy")
    if os.path.exists(ef):
        E = np.load(ef).astype(np.float32)
    else:
        S = SeqSampler(tr, a["T"])
        E = np.zeros((len(pl), 256), np.float16)
        for s in range(0, len(pl), 50000):
            idx = np.arange(s, min(s + 50000, len(pl)))
            E[idx] = embed2(model, S, idx, bs=512)
        np.save(ef, E)
        E = E.astype(np.float32)
        print(f"{name} train emb {time.time() - t0:.0f}s", flush=True)
    P = pl.max() + 1
    prof = {}
    for pn, m in (("b", col == 0), ("w", col == 1), ("all", np.ones(len(pl), bool))):
        Pm = np.zeros((P, E.shape[1]), np.float32)
        np.add.at(Pm, pl[m], E[m])
        Pm /= np.linalg.norm(Pm, axis=1, keepdims=True) + 1e-9
        prof[pn] = torch.tensor(Pm, device="cuda")
    if "W" in ck and os.environ.get("IDENT_W", "1") == "1":   # 訓練過的類別用分類頭權重當指紋
        tp = torch.tensor(ck["pid"], device="cuda")
        Wt = torch.tensor(ck["W"], device="cuda")
        others = torch.ones(P, dtype=torch.bool, device="cuda"); others[tp] = False
        for pn in prof:
            if WMAP:   # 沒訓練過的類別（驗證玩家）：平均指紋經線性映射到分類頭空間，否則尺度不同會變成熱門候選
                M = prof[pn][tp]
                A = torch.linalg.solve(M.T @ M + 1.0 * torch.eye(M.shape[1], device="cuda"), M.T @ Wt)
                prof[pn][others] = torch.nn.functional.normalize(prof[pn][others] @ A, dim=1)
            prof[pn][tp] = Wt
    sims = {}
    for sn, (g, games, self_p) in sets.items():
        g.color = (1 - g.color).astype(np.int8)                    # 對手視角
        eo = torch.tensor(embed2(model, SeqSampler(g, a["T"]), games, bs=512), device="cuda")
        g.color = (1 - g.color).astype(np.int8)
        opp_black = torch.tensor(g.color[games] == 1, device="cuda")[:, None]
        sc = torch.where(opp_black, eo @ prof["b"].T, eo @ prof["w"].T)
        if KNN:      # 和候選玩家同色的每一盤比，前 KNN 盤平均，與平均指紋各半
            sc = mix_knn(sc, eo, (1 - g.color[games]).astype(np.int64), E, pl, col, P)
        sims[sn] = {"col": sc, "all": eo @ prof["all"].T}
    return sims


def mix_knn(sc, eo, ocol, E, pl, col, P, pool=2000, bs=256):
    out = sc.clone()
    eo = torch.nn.functional.normalize(eo.float(), dim=1)
    for c in (0, 1):
        cand = np.flatnonzero(col == c)
        Ec = torch.nn.functional.normalize(torch.tensor(E[cand], device="cuda"), dim=1).half()
        pc = torch.tensor(pl[cand], device="cuda").long()
        sel = np.flatnonzero(ocol == c)
        for a in range(0, len(sel), bs):
            b = torch.tensor(sel[a:a + bs], device="cuda")
            v, i = (eo[b].half() @ Ec.T).float().topk(pool, 1)
            pid = pc[i]
            cnt = torch.zeros((len(b), P), device="cuda"); acc = torch.zeros((len(b), P), device="cuda")
            for j in range(pool):
                pj = pid[:, j:j + 1]
                ok = (cnt.gather(1, pj) < KNN).float()
                acc.scatter_add_(1, pj, v[:, j:j + 1] * ok); cnt.scatter_add_(1, pj, ok)
            knn = (acc + (KNN - cnt) * v[:, -1:]) / KNN
            out[b] = torch.where(cnt > 0, 0.5 * knn + 0.5 * sc[b], sc[b] - 0.05)
        del Ec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="fb3", help="逗號分隔；多個模型的相似度取平均")
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--csls", type=int, default=0, help="CSLS 的 k（0 = 不用）")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--trk", action="store_true")
    ap.add_argument("--wmap", action="store_true", help="驗證玩家的指紋映射到分類頭空間（微調模型用）")
    ap.add_argument("--knn", type=int, default=0, help="分色比對混入「最像的 N 盤」平均相似度（0 = 不用）")
    ap.add_argument("--valx", action="store_true",
                    help="驗證題的候選排除所有驗證玩家（模擬測試：對手若是其他測試玩家，訓練集裡沒有）")
    args = ap.parse_args()
    global WMAP, KNN
    WMAP = args.wmap
    KNN = args.knn
    out = os.path.join(WORK, "oppid_nn"); os.makedirs(out, exist_ok=True)
    d = np.load(os.path.join(WORK, "data.npz"))
    pl = d["player"]
    tr = G(d["moves"], d["offsets"], d["hd"], d["color"])
    vg = np.load(os.path.join(WORK, "kata", "val_games.npy"))
    sets = {"val": (tr, vg, pl[vg]),
            "test": (G(d["t_moves"], d["t_offsets"], d["t_hd"], d["t_color"]), np.arange(len(d["t_q"])), None)}
    if args.trk:      # KataGo 分析過的訓練玩家棋局（給單盤模型當訓練資料），排除該盤玩家本人
        tk = np.sort(np.concatenate([np.load(f)["games"] for f in sorted(
            __import__("glob").glob(os.path.join(WORK, "kata", "train_[0-9]*.npz")))]))
        sets["trk"] = (tr, tk, pl[tk])
    names = args.model.split(",")
    acc = None
    for n in names:
        s = embed_model(n, d, tr, sets, out)
        acc = s if acc is None else {k: {p: acc[k][p] + s[k][p] for p in s[k]} for k in s}
    tag = args.tag or ("+".join(names) if len(names) > 1 else names[0])
    if args.valx:
        import importlib.util
        sp = importlib.util.spec_from_file_location("c2common", os.path.join(HERE, "common.py"))
        c2 = importlib.util.module_from_spec(sp); sp.loader.exec_module(c2)
        isv = c2.split_players(d["rank"], pl)
        vmask = torch.zeros(pl.max() + 1, dtype=torch.bool, device="cuda")
        vmask[torch.tensor(np.unique(pl[isv]), device="cuda")] = True
    hub = {}
    if args.csls:   # CSLS：扣掉每位候選「跟誰都像」的程度（對所有查詢的前 k 名平均相似度）
        for pn in ("all", "col"):
            allq = torch.cat([acc[sn][pn] for sn in sets]) / len(names)
            hub[pn] = allq.topk(args.csls, 0).values.mean(0, keepdim=True)
    for sn, (g, games, self_p) in sets.items():
        res = {}
        for pn in ("all", "col"):
            s = acc[sn][pn] / len(names)
            if args.csls:
                s = s - 0.5 * hub[pn]
            if self_p is not None:
                s[torch.arange(len(games)), torch.tensor(self_p, device="cuda")] = -9
            if args.valx and sn in ("val", "trk"):     # trk（單盤 GBM 的訓練資料）也用同樣條件，才和測試一致
                s[:, vmask] = -9
            v, i = s.topk(args.top, 1)
            res[pn] = (i.cpu().numpy().astype(np.int32), v.cpu().numpy().astype(np.float32))
        np.savez(os.path.join(out, f"{tag}_{sn}.npz"), games=games,
                 idx_all=res["all"][0], sim_all=res["all"][1], idx_col=res["col"][0], sim_col=res["col"][1])
    print("done", tag, flush=True)


if __name__ == "__main__":
    main()
