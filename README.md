# AI CUP 2026 秋季賽 — 圍棋棋力與風格預測競賽 競賽二：從圍棋棋譜預測玩家棋力等級

最終提交（sub13）：Public 0.7339、Private 0.7332（第 27 名，共 175 隊）。

方法概要：每盤棋產生多個「這盤像哪個等級」的 10 維分數（落子模型似然、KataGo 棋步品質、**對手辨識**），
再用參數很少的條件 logit 把一題的 5–20 盤合成一個答案，最後選期望得分最高的等級。
對手辨識借用同隊在競賽一（從圍棋棋譜集辨識玩家）訓練的玩家風格嵌入模型，在本競賽的訓練資料上微調；
需要的模型程式與 b1 權重已複製在 `comp1/`；競賽一的完整程式在 https://github.com/arnold9487/aicup2026-go-player-id。

## 1. 環境

- Windows 11、Python 3.12.10、CUDA 12.8；GPU：NVIDIA RTX 5070（12 GB）
- 套件：`pip install -r requirements.txt`
  （torch 2.11、numpy 2.4、scipy 1.17、scikit-learn 1.9、pandas 3.0、numba 0.68、matplotlib 3.10）
- KataGo v1.18.2（Windows CUDA 版）與網路 `kata1-b18c384nbt-s9996604416-d4316597426`：
  從 https://github.com/lightvector/KataGo/releases 與 https://katagotraining.org/ 下載，
  把 `katago.exe`（及附帶的 dll）與網路（改名 `b18.bin.gz`）放進 `tools/katago/`，設定檔 `analysis.cfg` 已附（`maxVisits = 1`）。

## 2. 目錄

```
src/                程式（全部指令都在這裡執行）
comp1/src/          競賽一的模型定義：nn2.py（SeqStyle Transformer）、seqfeat.py（每手特徵）、board.py（圍棋規則）
comp1/models/       競賽一的風格嵌入權重（本倉庫附 b1_best.pt）
work/pol_v2/        分等級落子模型權重 model.pt 與訓練參數 args.json
work/ident/         對手辨識模型權重 ida1.pt、ida2.pt、ida3.pt
tools/katago/       KataGo 設定檔（執行檔與網路需自行下載）
report/             報告圖表程式與圖
aicup2026_go_training_v1.1/training/              官方訓練集（train_D.csv … train_6D.csv，需自行下載，不附）
aicup2026_rank_prediction_tests_20261030/tests/   官方測試集（需自行下載，不附）
```

依競賽規定，訓練資料與由訓練資料產生的中間檔（`work/` 下的 npz/npy）都不上傳，執行時會重新產生。

## 3. 本倉庫附的模型權重

| 檔案 | 內容 | 訓練方式 |
|---|---|---|
| `work/pol_v2/model.pt` | 分等級落子模型（殘差 CNN，10 塊 × 160 通道，20 個策略頭，468 萬參數） | 步驟 3，非驗證玩家 866,577 盤，50,000 步 |
| `work/ident/ida1.pt`、`ida2.pt`、`ida3.pt` | 對手辨識模型（SeqStyle 編碼器 + 8,007 類 CosFace 頭） | 步驟 9，分別由競賽一 fb3、fb1、fb2 出發，全部玩家微調 15,000 步 |
| `comp1/models/b1_best.pt` | 競賽一的風格嵌入模型 b1（SeqStyle Transformer，557 萬參數） | SupCon + 集合損失，官方訓練資料（不含保留驗證玩家），40,000 步 |

有了這些權重，可以跳過步驟 3 與步驟 9 的訓練。

## 4. 重現最終提交（依序執行，皆在 `src/` 下）

| 步驟 | 指令 | 輸入 → 輸出 | 時間（RTX 5070） |
|---|---|---|---|
| 1 資料轉檔 | `python prep.py` | 官方 CSV → `work/data.npz`（棋步、玩家、等級、執色、讓子；測試題） | 數分鐘 |
| 2 吃子資訊 | `python captures.py` | `data.npz` → `work/captures.npz` | 數分鐘 |
| 3 落子模型 v2 | `python train_policy2.py --name pol_v2 --steps 50000 --eval_every 10000` | → `work/pol_v2/model.pt`（已附，可跳過） | 5.6 小時 |
| 4 每盤似然 | `python compute2.py --pol pol_v2` | → `work/pol_v2/{val,test}_ll.npy`、`*_ll_opp.npy`、`val_ll_games.npy` | 約 25 分鐘 |
| 5 每手似然 | `python dump_moves.py --pol pol_v2` | → `work/pol_v2/moves_{train,val,test}.npz` | 約 30 分鐘 |
| 6 KataGo 分析 | `python kata.py --all` | 測試 10,000 盤、驗證玩家每人 ≤40 盤、訓練玩家每人 ≤12 盤 → `work/kata/{test,val,train}_NNN.npz` | 約 7.5 小時（可中斷續跑） |
| 7 KataGo 單盤模型 | `python kata_feat.py` | → `work/kata/feat_*.npz`、`{val,test}_game_logp.npy`（來源 `kata`） | 數分鐘 |
| 8 開局比對 | `VALX=1 python oppid.py` | → `work/oppid/{val,test}_logp_x.npy`（來源 `oppidx`） | 數分鐘 |
| 9 辨識模型微調 | `python train_ident.py --name ida1 --init fb3 --all`<br>`python train_ident.py --name ida2 --init fb1 --all`<br>`python train_ident.py --name ida3 --init fb2 --all` | 競賽一 `comp1/models/{fb3,fb1,fb2}_best.pt` → `work/ident/ida{1,2,3}.pt`（已附，可跳過） | 每個約 45 分鐘 |
| 10 對手辨識比對 | `python oppid_nn.py --model ida1,ida1,ida2,ida2,ida3,ida3,fb1,fb2,fb3,f3,b1,b2,b4,b5 --csls 10 --tag ea11 --valx --trk` | → `work/oppid_nn/ea11_{val,test,trk}.npz`（每盤前 50 名候選對手與相似度） | 約 1 小時 |
| 11 對手等級分布 | `python oppid_nn_feat.py --model ea11 --outcome` | → `work/oppid_nn/{val,test}_logp_ea11_{colo,allo}.npy`（來源 `nn_ea11_colo/allo`） | 數分鐘 |
| 12 合併單盤 GBM | `python game_gbm2.py --pol pol_v2 --tag ea11` | → `work/pol_v2/gg_j_{val,test}.npy`（來源 `gg_j`） | 約 10 分鐘 |
| 13 第二層與輸出 | `python stage3.py --pol pol_v2 --combos own+opp+kata+oppidx+nn_ea11_colo+nn_ea11_allo+gg_j --out submission.csv` | → `submissions/candidates/submission.csv` | 約 5 分鐘 |

步驟 13 會印出本地驗證分數（誠實協定 0.7598）。我們在本機以當時的中間產物重跑步驟 13，800 題答案和上傳的 sub13 完全相同。

**關於步驟 10 需要的競賽一模型**：比對用 14 個模型（ida1–3 各兩次，加上競賽一的 fb1、fb2、fb3、f3、b1、b2、b4、b5）。
其中 fb1、fb2、fb3、f3、b2、b4、b5 七個權重已在賽後清理時刪除，本倉庫只附 b1。
要完整重現，需以競賽一倉庫（https://github.com/arnold9487/aicup2026-go-player-id）的 `src/train2.py` 依下列參數重新訓練（資料準備見該倉庫 README），把 `*_best.pt` 放進 `comp1/models/`（隨機性使結果不會逐位元相同）：

| 模型 | `train2.py` 參數（共同：`--steps 40000 --T 256 --d 256 --layers 6 --temp 0.07 --loss supcon`） |
|---|---|
| f3 | `--bs 256 --lr 0.0007 --all_players --drop 0.2 --crop 0.5 --seed 3` |
| b2 | `--bs 384 --lr 0.0007 --kper 8 --drop 0.2 --crop 0.5 --seed 12 --setloss 1.0` |
| b4 | `--bs 384 --lr 0.0007 --kper 6 --drop 0.2 --crop 0.5 --seed 14 --setloss 3.0` |
| b5 | `--steps 80000 --bs 384 --lr 0.0007 --kper 6 --drop 0.2 --crop 0.5 --seed 15 --setloss 1.0` |
| fb1 | `--bs 384 --lr 0.0007 --all_players --kper 6 --drop 0.2 --crop 0.5 --seed 21 --setloss 1.0` |
| fb2 | `--bs 384 --lr 0.0007 --all_players --kper 8 --drop 0.2 --crop 0.5 --seed 22 --setloss 1.0` |
| fb3 | `--bs 384 --lr 0.0007 --all_players --kper 6 --drop 0.2 --crop 0.5 --seed 23 --setloss 1.0` |

## 5. 重要模組

- `common.py`：等級表、計分矩陣 `GAIN`、`split_players`（每級 10% 玩家當驗證，seed 0）、`make_questions`（仿測試集出題）、`decide`（期望得分最大）。
- `train_policy2.py`：分等級落子模型（殘差 CNN，10 塊 × 160 通道，20 個策略頭：10 個等級 × 自己 / 對手）。`train_cnn.py`、`train_policy.py`、`train_seq.py` 提供棋盤特徵與共用元件。
- `kata.py`、`kata_feat.py`：KataGo 分析引擎介面與每盤特徵。
- `oppid.py`：對手前 20 手的落點 naive Bayes，比對 8,007 位訓練玩家。
- `oppid_nn.py`：用風格嵌入模型從「對手視角」嵌入每盤棋，和每位訓練玩家的指紋（全部 / 執黑 / 執白）算餘弦相似度，CSLS 去熱門偏差；`--valx` 為誠實協定（驗證題的候選排除所有驗證玩家）。
- `train_ident.py`：把 8,007 位玩家當類別，以 CosFace 微調競賽一的嵌入模型。
- `oppid_nn_feat.py`：前 50 名候選 → 對手等級分布（溫度、棋局數先驗、讓子位移）→ 依勝負的不對稱等級差核 → 玩家等級分布。
- `game_gbm.py`、`game_gbm2.py`：每盤 247 維特徵（分階段似然 + KataGo + 對手辨識統計）的梯度提升樹。
- `stage2.py`（`fit_cl`、`cl_scores`、`run_cl`）、`stage3.py`：條件 logit 第二層，按玩家兩折評估，再用全部驗證玩家擬合後預測測試集；`gbm.py` 提供輸出提交檔。
- `report/fig_data.py`、`report/make_figs.py`：報告的消融實驗與圖表（需先跑完步驟 1–12）。

## 6. 外部資源

- KataGo（MIT 授權）與 b18 網路：取得每一手的勝率、目差、策略機率，只推論、未修改。
- 同隊競賽一自行訓練的風格嵌入模型（fb1、fb2、fb3、f3、b1、b2、b4、b5），只用主辦方提供的訓練資料訓練；程式見 https://github.com/arnold9487/aicup2026-go-player-id。
- 未使用任何外部棋譜資料。
