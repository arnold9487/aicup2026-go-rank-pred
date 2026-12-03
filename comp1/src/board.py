"""numba 棋盤模擬 + 產生每一手的特徵平面（以該玩家視角）。"""
import numpy as np
from numba import njit, prange

N = 19
NN = 361
C = 20  # 特徵平面數


def _neighbors():
    nb = -np.ones((NN, 4), np.int32)
    for p in range(NN):
        r, c = divmod(p, N)
        k = 0
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < N and 0 <= cc < N:
                nb[p, k] = rr * N + cc
                k += 1
    return nb


NB = _neighbors()


@njit(cache=True)
def _group(board, p, nb, mark, stamp, stack, members, libmark):
    """回傳 (成員數, 氣數)；成員寫入 members。"""
    col = board[p]
    sp = 0; stack[sp] = p; sp += 1
    mark[p] = stamp
    nm = 0; nl = 0
    while sp > 0:
        sp -= 1; q = stack[sp]
        members[nm] = q; nm += 1
        for k in range(4):
            r = nb[q, k]
            if r < 0:
                break
            if board[r] == 0:
                if libmark[r] != stamp:
                    libmark[r] = stamp; nl += 1
            elif board[r] == col and mark[r] != stamp:
                mark[r] = stamp; stack[sp] = r; sp += 1
    return nm, nl


@njit(cache=True)
def _play(board, p, col, nb, mark, libmark, stamp, stack, members):
    board[p] = col
    opp = 3 - col
    for k in range(4):
        r = nb[p, k]
        if r < 0:
            break
        if board[r] == opp:
            stamp += 1
            nm, nl = _group(board, r, nb, mark, stamp, stack, members, libmark)
            if nl == 0:
                for i in range(nm):
                    board[members[i]] = 0
    stamp += 1
    nm, nl = _group(board, p, nb, mark, stamp, stack, members, libmark)
    if nl == 0:  # 自殺手（理論上不會）
        for i in range(nm):
            board[members[i]] = 0
    return stamp


@njit(cache=True)
def _fill(board, me, nb, mark, libmark, stamp, stack, members, libs, out):
    """out: [C, 361] uint8 的前 9 個平面：己/敵/空/己氣1,2,3+/敵氣1,2,3+"""
    for p in range(NN):
        libs[p] = -1
    for p in range(NN):
        if board[p] != 0 and libs[p] < 0:
            stamp += 1  # 每組用新 stamp，氣不會互相干擾
            nm, nl = _group(board, p, nb, mark, stamp, stack, members, libmark)
            for i in range(nm):
                libs[members[i]] = nl
    for p in range(NN):
        b = board[p]
        if b == 0:
            out[2, p] = 1
        else:
            l = libs[p]
            li = 0 if l <= 1 else (1 if l == 2 else 2)
            if b == me:
                out[0, p] = 1; out[3 + li, p] = 1
            else:
                out[1, p] = 1; out[6 + li, p] = 1
    return stamp


@njit(cache=True)
def game_planes(moves, first, par, color, hd, ts, out, nb):
    """ts: 排序好的取樣手序（皆為該玩家的手）。out: [len(ts), C, 361] uint8（需先清零）。"""
    board = np.zeros(NN, np.int8)
    mark = np.zeros(NN, np.int32)
    libmark = np.zeros(NN, np.int32)
    stack = np.empty(NN, np.int32)
    members = np.empty(NN, np.int32)
    libs = np.zeros(NN, np.int32)
    stamp = 1
    me = 1 + color  # 1 黑 2 白
    j = 0
    T = len(moves)
    for t in range(T):
        if j >= len(ts):
            break
        if t == ts[j]:
            o = out[j]
            stamp = _fill(board, me, nb, mark, libmark, stamp, stack, members, libs, o)
            for h in range(5):  # 前 5 手位置
                tt = t - 1 - h
                if tt >= 0 and moves[tt] < NN:
                    o[9 + h, moves[tt]] = 1
            for p in range(NN):
                o[14, p] = 1
                if color == 1:
                    o[15, p] = 1
                if hd > 0:
                    o[17, p] = 1
            ph = min(255, (t * 255) // 300)
            for p in range(NN):
                o[16, p] = ph
            if moves[t] < NN:
                o[18, moves[t]] = 1
            else:
                for p in range(NN):
                    o[19, p] = 1
            j += 1
        mv = moves[t]
        if mv < NN:
            col = 1 + ((t + first) % 2)  # 1 黑 2 白
            if board[mv] == 0:
                stamp = _play(board, mv, col, nb, mark, libmark, stamp, stack, members)
    return stamp


@njit(parallel=True, cache=True, nogil=True)
def batch_planes(all_moves, offsets, gidx, first, par, color, hd, ts_flat, ts_off, out, nb):
    """多盤並行。out: [sum K, C, 361]，ts_off 為每盤在 ts_flat/out 的起點。"""
    for b in prange(len(gidx)):
        g = gidx[b]
        m = all_moves[offsets[g]:offsets[g + 1]]
        a, e = ts_off[b], ts_off[b + 1]
        game_planes(m, first[g], par[g], color[g], hd[g], ts_flat[a:e], out[a:e], nb)
