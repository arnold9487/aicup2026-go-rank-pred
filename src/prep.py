"""把訓練集與測試集的 SGF 轉成 numpy 陣列，存到 work/data.npz。

每一手編碼成 uint16：低 9 位是座標 (y*19+x, 0..360；361 表示 pass)，
第 9 位 (512) 表示白棋落子。所有棋局的手串接成一條 flat 陣列，用 offsets 切分。
"""
import os
import re
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(ROOT, "aicup2026_go_training_v1.1", "training")
TEST_DIR = os.path.join(ROOT, "aicup2026_rank_prediction_tests_20261030", "tests")
OUT = os.path.join(ROOT, "work")
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]

MOVE_RE = re.compile(r";([BW])\[([a-s]{2})?\]")
HD_RE = re.compile(r"HD\[(\d+)\]")
PASS = 361


def encode(sgf):
    out = []
    for c, xy in MOVE_RE.findall(sgf):
        v = PASS if not xy else (ord(xy[1]) - 97) * 19 + (ord(xy[0]) - 97)
        out.append(v | (512 if c == "W" else 0))
    m = HD_RE.search(sgf)
    return np.asarray(out, dtype=np.uint16), int(m.group(1)) if m else 0


def pack(sgfs):
    seqs, hds = zip(*(encode(s) for s in sgfs))
    lens = np.fromiter((len(s) for s in seqs), dtype=np.int64, count=len(seqs))
    offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
    np.cumsum(lens, out=offsets[1:])
    return np.concatenate(seqs), offsets, np.asarray(hds, dtype=np.int8)


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    df = pd.concat(
        [pd.read_csv(os.path.join(TRAIN_DIR, f"train_{r}.csv")) for r in RANKS],
        ignore_index=True,
    )
    print(f"read train {len(df)} rows in {time.time() - t0:.0f}s", flush=True)
    moves, offsets, hd = pack(df["sgf_content"].tolist())
    print(f"encoded train in {time.time() - t0:.0f}s, {len(moves)} moves", flush=True)
    player_codes, player_names = pd.factorize(df["player_id"])
    rank = df["rank"].map({r: i for i, r in enumerate(RANKS)}).to_numpy(np.int8)
    color = (df["color"] == "W").to_numpy(np.int8)

    # 測試集：每題展開成多盤，記錄所屬題號
    t_moves, t_offsets, t_hd, t_color, t_q, q_ids = [], [], [], [], [], []
    for name in ["public", "private"]:
        t = pd.read_csv(os.path.join(TEST_DIR, f"rank_prediction_test_{name}.csv"),
                        dtype=str, keep_default_na=False)
        for _, r in t.iterrows():
            qi = len(q_ids)
            q_ids.append(r["question_id"])
            for i in range(1, int(r["num_games"]) + 1):
                t_moves.append(r[f"sgf_{i}"])
                t_color.append(1 if r[f"color_{i}"] == "W" else 0)
                t_q.append(qi)
    tm, to, th = pack(t_moves)

    np.savez(
        os.path.join(OUT, "data.npz"),
        moves=moves, offsets=offsets, hd=hd, rank=rank, color=color,
        player=player_codes.astype(np.int32), player_names=np.asarray(player_names, dtype=str),
        game_id=df["game_id"].to_numpy(str),
        t_moves=tm, t_offsets=to, t_hd=th, t_color=np.asarray(t_color, np.int8),
        t_q=np.asarray(t_q, np.int32), q_ids=np.asarray(q_ids, dtype=str),
    )
    print(f"saved in {time.time() - t0:.0f}s", flush=True)

    # 健全性檢查：落子是否黑白交替、第一手是誰
    first_white = (moves[offsets[:-1]] & 512) > 0
    for h in range(10):
        m = hd == h
        if m.any():
            print(f"HD={h}: games {m.sum()}, first move white {first_white[m].mean():.3f}")
    w = (moves & 512) > 0
    same = w[1:] == w[:-1]
    boundary = np.zeros(len(moves) - 1, bool)
    boundary[offsets[1:-1] - 1] = True
    print("non-alternating consecutive moves:", int((same & ~boundary).sum()))
    lens = np.diff(offsets)
    print("length pct:", np.percentile(lens, [0, 1, 50, 99, 99.9, 100]))
    print("passes:", int(((moves & 511) == PASS).sum()))


if __name__ == "__main__":
    main()
