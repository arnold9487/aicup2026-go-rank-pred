"""用 KataGo 分析引擎（每個局面 1 次神經網路評估）取得每一手的品質訊號。

每盤輸出 (L+1 個局面)：黑方勝率、黑方領先目數；(L 手)：實際落點在 KataGo 策略下的機率與名次。
結果存成 work/kata/<tag>.npz，鍵：games, offsets(每盤手數的累積), winrate, lead, pol, prank。

用法：python kata.py --tag val --n 200        # 抽 200 盤驗證棋局測速
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from common import ROOT, WORK, load_data

KDIR = os.path.join(ROOT, "tools", "katago")
COLS = "ABCDEFGHJKLMNOPQRST"


def torch_lib():
    import importlib.util
    return os.path.join(os.path.dirname(importlib.util.find_spec("torch").origin), "lib")


def start(model="b18.bin.gz", human=None):
    env = dict(os.environ)
    env["PATH"] = torch_lib() + os.pathsep + env["PATH"]
    cmd = [os.path.join(KDIR, "katago.exe"), "analysis", "-config", "analysis.cfg", "-model", model]
    if human:
        cmd += ["-human-model", human]
    return subprocess.Popen(cmd, cwd=KDIR, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=open(os.path.join(KDIR, os.environ.get("KATA_STDERR", "stderr.txt")), "w"), text=True, bufsize=1)


def query(qid, toks, hd):
    mv = []
    for t in toks:
        c = int(t) & 511
        mv.append(["W" if int(t) & 512 else "B", COLS[c % 19] + str(19 - c // 19)])
    return {"id": qid, "moves": mv, "rules": "chinese", "komi": 0.5 if hd == 1 else 7.5,
            "boardXSize": 19, "boardYSize": 19, "analyzeTurns": list(range(len(mv) + 1)),
            "includePolicy": True, "maxVisits": 1}


def analyze(moves, offsets, hd, games, model="b18.bin.gz"):
    """games：盤 index 陣列。回傳 dict of 攤平陣列。"""
    p = start(model)
    L = (offsets[games + 1] - offsets[games]).astype(np.int64)
    off = np.concatenate([[0], np.cumsum(L)])          # 手
    poff = np.concatenate([[0], np.cumsum(L + 1)])     # 局面
    wr = np.zeros(poff[-1], np.float32); lead = np.zeros(poff[-1], np.float32)
    pol = np.zeros(off[-1], np.float32); prank = np.zeros(off[-1], np.int16)
    pmax = np.zeros(off[-1], np.float32)

    def feed():
        for i, g in enumerate(games):
            p.stdin.write(json.dumps(query(str(i), moves[offsets[g]:offsets[g + 1]], int(hd[g]))) + "\n")
        p.stdin.flush()

    threading.Thread(target=feed, daemon=True).start()
    total, done, t0 = int(poff[-1]), 0, time.time()
    while done < total:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError("katago exited; see tools/katago/stderr.txt")
        r = json.loads(line)
        if "error" in r:
            raise RuntimeError(line)
        i, t = int(r["id"]), r["turnNumber"]
        wr[poff[i] + t] = r["rootInfo"]["winrate"]
        lead[poff[i] + t] = r["rootInfo"]["scoreLead"]
        if t < L[i]:
            g = games[i]
            c = int(moves[offsets[g] + t]) & 511
            pl = np.asarray(r["policy"], np.float32)
            v = pl[c]
            pol[off[i] + t] = max(v, 0)
            prank[off[i] + t] = int((pl > v).sum())
            pmax[off[i] + t] = pl.max()
        done += 1
        if done % 20000 == 0:
            print(f"{done}/{total} {done / (time.time() - t0):.0f} pos/s", flush=True)
    p.stdin.close(); p.wait()
    print(f"total {total} positions, {total / (time.time() - t0):.0f} pos/s", flush=True)
    return dict(games=games, offsets=off, winrate=wr, lead=lead, pol=pol, prank=prank, pmax=pmax)


def analyze_human(moves, offsets, hd, games, profiles):
    """Human-SL 模型：每手實際落點在各段位設定下的 log 機率。回傳 offsets, lp (手數, len(profiles)) float16。"""
    p = start("human.bin.gz")
    L = (offsets[games + 1] - offsets[games]).astype(np.int64)
    off = np.concatenate([[0], np.cumsum(L)])
    lp = np.zeros((off[-1], len(profiles)), np.float16)

    # 一次全部送進去會讓 KataGo 排隊的請求吃光記憶體（bad allocation），所以限制同時在途的請求數
    slots = threading.Semaphore(600)
    left = {}

    def feed():
        for i, g in enumerate(games):
            q = query("", moves[offsets[g]:offsets[g + 1]], int(hd[g]))
            q["analyzeTurns"] = list(range(int(L[i])))
            for j, prof in enumerate(profiles):
                if L[i] == 0:
                    continue
                slots.acquire()
                q["id"] = f"{i}_{j}"
                left[q["id"]] = int(L[i])
                q["overrideSettings"] = {"humanSLProfile": prof}
                p.stdin.write(json.dumps(q) + "\n")
                p.stdin.flush()

    threading.Thread(target=feed, daemon=True).start()
    total, done, t0 = int(off[-1]) * len(profiles), 0, time.time()
    while done < total:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError("katago exited; see tools/katago/stderr.txt")
        r = json.loads(line)
        if "error" in r:
            raise RuntimeError(line)
        i, j = map(int, r["id"].split("_"))
        left[r["id"]] -= 1
        if left[r["id"]] == 0:
            del left[r["id"]]
            slots.release()
        t = r["turnNumber"]
        c = int(moves[offsets[games[i]] + t]) & 511
        pl = r.get("humanPolicy") or r["policy"]
        lp[off[i] + t, j] = np.log(max(pl[c], 1e-6))
        done += 1
        if done % 100000 == 0:
            print(f"{done}/{total} {done / (time.time() - t0):.0f} pos/s", flush=True)
    p.stdin.close(); p.wait()
    print(f"total {total} evals, {total / (time.time() - t0):.0f}/s", flush=True)
    return off, lp


def pick_games(d, per_train=12, per_val=40, seed=0):
    """訓練玩家每人最多 per_train 盤、驗證玩家每人最多 per_val 盤（只取 HD<=1）。"""
    from common import split_players
    rng = np.random.default_rng(seed)
    is_val = split_players(d["rank"], d["player"])
    ok = np.flatnonzero(d["hd"] <= 1)
    ok = ok[rng.permutation(len(ok))]
    order = ok[np.argsort(d["player"][ok], kind="stable")]
    pl = d["player"][order]
    first = np.r_[0, np.flatnonzero(np.diff(pl)) + 1]
    pos = np.arange(len(order)) - np.repeat(first, np.diff(np.r_[first, len(order)]))
    v = is_val[order]
    return np.sort(order[~v & (pos < per_train)]), np.sort(order[v & (pos < per_val)])


def run_set(name, moves, offsets, hd, games, chunk=4000):
    out_dir = os.path.join(WORK, "kata")
    os.makedirs(out_dir, exist_ok=True)
    for ci, s in enumerate(range(0, len(games), chunk)):
        path = os.path.join(out_dir, f"{name}_{ci:03d}.npz")
        if os.path.exists(path):
            continue
        t0 = time.time()
        out = analyze(moves, offsets, hd, games[s:s + chunk])
        np.savez(path, **out)
        print(f"[{name}] chunk {ci} saved ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="bench")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--all", action="store_true", help="依序分析 測試集 → 驗證玩家 → 訓練玩家抽樣（可中斷續跑）")
    args = ap.parse_args()
    d = load_data()
    if args.all:
        tr, va = pick_games(d)
        print(f"test {len(d['t_hd'])} games, val {len(va)}, train {len(tr)}", flush=True)
        run_set("test", d["t_moves"], d["t_offsets"], d["t_hd"], np.arange(len(d["t_hd"])))
        run_set("val", d["moves"], d["offsets"], d["hd"], va)
        run_set("train", d["moves"], d["offsets"], d["hd"], tr)
        return
    games = np.random.default_rng(0).choice(np.flatnonzero(d["hd"] <= 1), args.n, replace=False)
    out = analyze(d["moves"], d["offsets"], d["hd"], np.sort(games))
    os.makedirs(os.path.join(WORK, "kata"), exist_ok=True)
    np.savez(os.path.join(WORK, "kata", args.tag + ".npz"), **out)


if __name__ == "__main__":
    main()
