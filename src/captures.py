"""依圍棋規則重播每盤棋，算出每一手的吃子資訊，存到 work/captures.npz。

輸出（和 data.npz 的 moves / t_moves 一一對應）：
- removed_at：這手下的子在本局第幾手被提掉（局內 index）；沒被提掉為 -1。
- n_capt：這手提掉幾顆對方的子。
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import WORK, load_data  # noqa: E402

N = 19
NEI = []
for _i in range(N * N):
    _y, _x = divmod(_i, N)
    NEI.append(tuple(j for j, ok in ((_i - N, _y > 0), (_i + N, _y < N - 1),
                                       (_i - 1, _x > 0), (_i + 1, _x < N - 1)) if ok))
PASS = 361


def replay(seq):
    """seq：uint16 陣列（低 9 位座標，512 表白棋）。回傳 (removed_at, n_capt)。"""
    n = len(seq)
    removed_at = np.full(n, -1, np.int16)
    n_capt = np.zeros(n, np.uint8)
    color = [0] * (N * N)   # 0 空、1 黑、2 白
    owner = [-1] * (N * N)  # 該點目前的子是第幾手下的
    for t in range(n):
        v = int(seq[t])
        p = v & 511
        if p == PASS:
            continue
        me = 2 if v & 512 else 1
        opp = 3 - me
        color[p] = me
        owner[p] = t
        captured = 0
        for q in NEI[p]:
            if color[q] != opp:
                continue
            # 找出 q 所在的棋串，檢查有沒有氣
            stack, seen, alive = [q], {q}, False
            while stack and not alive:
                a = stack.pop()
                for b in NEI[a]:
                    cb = color[b]
                    if cb == 0:
                        alive = True
                        break
                    if cb == opp and b not in seen:
                        seen.add(b)
                        stack.append(b)
            if not alive:
                for a in seen:
                    removed_at[owner[a]] = t
                    color[a] = 0
                    owner[a] = -1
                captured += len(seen)
        n_capt[t] = min(captured, 255)
        if captured == 0:
            # 自殺手（規則上不該出現，保險起見處理）
            stack, seen, alive = [p], {p}, False
            while stack and not alive:
                a = stack.pop()
                for b in NEI[a]:
                    cb = color[b]
                    if cb == 0:
                        alive = True
                        break
                    if cb == me and b not in seen:
                        seen.add(b)
                        stack.append(b)
            if not alive:
                for a in seen:
                    removed_at[owner[a]] = t
                    color[a] = 0
                    owner[a] = -1
    return removed_at, n_capt


def work(args):
    moves, offsets = args
    ra = np.empty(len(moves), np.int16)
    nc = np.empty(len(moves), np.uint8)
    base = offsets[0]
    for i in range(len(offsets) - 1):
        s, e = offsets[i] - base, offsets[i + 1] - base
        ra[s:e], nc[s:e] = replay(moves[s:e])
    return ra, nc


def run(moves, offsets, pool, chunk=5000):
    jobs = []
    for i in range(0, len(offsets) - 1, chunk):
        o = offsets[i:i + chunk + 1]
        jobs.append((moves[o[0]:o[-1]], o))
    res = pool.map(work, jobs, chunksize=1)
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


def main():
    t0 = time.time()
    data = load_data()
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        t_ra, t_nc = run(data["t_moves"], data["t_offsets"], pool)
        print(f"test done {time.time() - t0:.0f}s", flush=True)
        ra, nc = run(data["moves"], data["offsets"], pool)
        print(f"train done {time.time() - t0:.0f}s", flush=True)
    np.savez(os.path.join(WORK, "captures.npz"), removed_at=ra, n_capt=nc,
             t_removed_at=t_ra, t_n_capt=t_nc)
    print("capture moves share:", float((nc > 0).mean()),
          "stones later captured share:", float((ra >= 0).mean()))


if __name__ == "__main__":
    main()
