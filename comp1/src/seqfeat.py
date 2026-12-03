"""逐手 token 特徵（numba）：每手記錄落點、7x7 局部盤面（下子方視角、含氣數）、提子數、落子後的氣。

輸出（每盤最多 T 手）：
  pos   [T] int16   0..360，361 = pass，-1 = padding
  patch [T, 49] uint8  0 盤外 1 空 2..4 己方子氣 1/2/3+ 5..7 對方子氣 1/2/3+，pass 時全 8
  cap   [T] uint8    此手提子數 0..3（3=3+）
  lib   [T] uint8    落子後己方此塊的氣 0..3（1,2,3,4+）
  mine  [T] uint8    1 = 目標玩家下的手
"""
import numpy as np
from numba import njit, prange
from board import NB, _group, _play

R = 3
P = (2 * R + 1) ** 2


@njit(cache=True)
def _game_seq(moves, first, color, T, nb, pos, patch, cap, lib, mine):
    NN = 361
    board = np.zeros(NN, np.int8)
    mark = np.zeros(NN, np.int32)
    libmark = np.zeros(NN, np.int32)
    stack = np.empty(NN, np.int32)
    members = np.empty(NN, np.int32)
    libs = np.full(NN, -1, np.int32)
    stamp = 1
    n = min(T, len(moves))
    for t in range(n):
        mv = moves[t]
        col = 1 + ((t + first) % 2)
        mine[t] = 1 if col == 1 + color else 0
        pos[t] = mv
        if mv >= NN:
            for k in range(P):
                patch[t, k] = 8
            continue
        # 計算局部範圍內各子的氣
        r0 = mv // 19; c0 = mv % 19
        for dr in range(-R, R + 1):
            for dc in range(-R, R + 1):
                rr = r0 + dr; cc = c0 + dc
                if 0 <= rr < 19 and 0 <= cc < 19:
                    libs[rr * 19 + cc] = -1
        k = 0
        for dr in range(-R, R + 1):
            for dc in range(-R, R + 1):
                rr = r0 + dr; cc = c0 + dc
                if rr < 0 or rr >= 19 or cc < 0 or cc >= 19:
                    patch[t, k] = 0
                else:
                    q = rr * 19 + cc
                    b = board[q]
                    if b == 0:
                        patch[t, k] = 1
                    else:
                        if libs[q] < 0:
                            stamp += 1
                            nm, nl = _group(board, q, nb, mark, stamp, stack, members, libmark)
                            for i in range(nm):
                                libs[members[i]] = nl
                        l = libs[q]
                        li = 0 if l <= 1 else (1 if l == 2 else 2)
                        patch[t, k] = (2 if b == col else 5) + li
                k += 1
        if board[mv] != 0:  # 異常（不應發生）
            cap[t] = 0; lib[t] = 0
            continue
        before = 0
        for q in range(NN):
            if board[q] == 3 - col:
                before += 1
        stamp = _play(board, mv, col, nb, mark, libmark, stamp, stack, members)
        after = 0
        for q in range(NN):
            if board[q] == 3 - col:
                after += 1
        cap[t] = min(3, before - after)
        if board[mv] != 0:
            stamp += 1
            nm, nl = _group(board, mv, nb, mark, stamp, stack, members, libmark)
            lib[t] = min(3, max(0, nl - 1))
        # libs 快取在下一手前全部失效
        for i in range(NN):
            libs[i] = -1
    for t in range(n, T):
        pos[t] = -1


@njit(parallel=True, cache=True, nogil=True)
def batch_seq(all_moves, offsets, gidx, first, color, T, nb, pos, patch, cap, lib, mine):
    for b in prange(len(gidx)):
        g = gidx[b]
        _game_seq(all_moves[offsets[g]:offsets[g + 1]], first[g], color[g], T, nb,
                  pos[b], patch[b], cap[b], lib[b], mine[b])


class SeqSampler:
    def __init__(self, g, T=256):
        self.g, self.T = g, T
        self.first = g.first.astype(np.int64); self.color = g.color.astype(np.int64)

    def batch(self, gidx):
        B, T = len(gidx), self.T
        pos = np.empty((B, T), np.int16); patch = np.zeros((B, T, P), np.uint8)
        cap = np.zeros((B, T), np.uint8); lib = np.zeros((B, T), np.uint8); mine = np.zeros((B, T), np.uint8)
        batch_seq(self.g.moves, self.g.offsets, np.asarray(gidx, np.int64), self.first, self.color, T, NB,
                  pos, patch, cap, lib, mine)
        hd = self.g.hd[gidx].astype(np.int64)
        col = self.color[gidx]
        return pos, patch, cap, lib, mine, hd, col
