# Residual RL 重現：方塊插入模擬

用 MuJoCo 模擬重現論文 **Residual Reinforcement Learning for Robot Control**（Johannink et al., arXiv 1812.03201）的 Fig. 2、Fig. 3、Fig. 4。

- **π_H**：手寫的 P 控制器（kp = 0.5），每回合帶 ±9 mm 的瞄準誤差。
- **Residual RL**：π_H + TD3 學出來的修正量。
- **Q2**：重現論文的設定。
- **Q3**：Q2 再加「成功時給一次 +0.5 獎勵」，評論家的目標值上限從 0 改成 0.5。

![Fig. 2：Q2、Q3 Residual RL 與 Only RL 的成功率，跟論文比較](results/figs/fig2.png)

| Fig. 4(a)：立木旋轉 | π_H 與 RL 的分工（Q2） |
|---|---|
| ![Fig. 4(a)](results/figs/fig4a_success.png) | ![分工](results/figs/share_Q2.png) |

repo 裡附了 Q2、Q3、Only RL（Q2、Q3 兩種設定）各 10 個 seed 訓練 500K 步後的網路，**不用重新訓練**就能跑模擬、重畫所有圖。

**目錄**：[安裝](#0-安裝)｜[快速開始：用訓練好的網路](#快速開始直接用訓練好的網路不用訓練)｜[Fig. 2](#1-fig-2residual-rl-vs-only-rl積木不轉)｜[Fig. 3](#2-fig-3積木各自轉-020以及控制偏差-μ)｜[Fig. 4](#3-fig-4三種干擾各-10-個-seed--300k-步)｜[跑模擬的參數](#4-選-π_hq2-或-q3跑訓練好500k的模擬)｜[分工分析](#5-π_h-和-rl-的分工)

---

## 0. 安裝

需要 Linux、Docker。有 NVIDIA 顯示卡的話，可以開 MuJoCo 視窗看模擬過程；沒有的話，可以改成錄影片。

```bash
git clone https://github.com/Oliver-17/Residual-RL-block-insertion-reproduction.git residualrl_ws
cd residualrl_ws
docker build -t residualrl:latest docker/          # 第一次要先建 image，大約 5～10 分鐘
./docker/run.sh python scripts/test_env.py         # 檢查環境沒問題
```

- `./docker/run.sh` 會把這個資料夾掛到容器裡的 `/ws`。
- 後面所有指令都是 `./docker/run.sh python ...` 的形式，跑完容器就會自動關掉。
- 只打 `./docker/run.sh` 則會進入容器的命令列。
- 電腦沒有 NVIDIA 顯示卡時，把 `docker/run.sh` 裡的 `--gpus all` 拿掉，然後用錄影片的方式看結果（見第 4 節）。

## 快速開始：直接用訓練好的網路（不用訓練）

repo 裡已經附了訓練 500K 步後的網路，裝好 Docker image 就能直接跑：

```bash
# π_H 自己做、Q2、Q3，各跑 20 回合，印出每回合結果和成功率
./docker/run.sh python scripts/run_policy.py --policy pih --episodes 20
./docker/run.sh python scripts/run_policy.py --policy Q2  --episodes 20
./docker/run.sh python scripts/run_policy.py --policy Q3  --episodes 20

# 開視窗看 Q2 怎麼插（需要螢幕）：一回合接一回合播，關掉視窗或按 Ctrl+C 才停
./docker/run.sh python scripts/run_policy.py --policy Q2 --view
./docker/run.sh python scripts/run_policy.py --policy Q2 --view --speed 0.2   # 慢動作（0.2 倍速）

# 沒有螢幕：錄成影片
./docker/run.sh env MUJOCO_GL=egl python scripts/run_policy.py --policy Q3 --episodes 5 --video results/videos/q3.mp4
```

輸出長這樣：

```
Q2 seed 0 @ 500K | r=0.0 mu=0.0 sigma=0.0
  episode 0 (seed 10000): success  steps 12  return -0.85
  ...
success 9/10 = 90%   mean return -0.87
```

- **換一個網路**：每種設定都有 10 個訓練好的網路，用 `--seed 0`～`--seed 9` 選。
- **換其他步數的存檔**：repo 只附 500K 的網路，`--step` 選其他步數要先自己訓練（第 1 節）。
- **加干擾**：`--rot 0.2`、`--mu 0.1`、`--sigma 0.05` 可以在測試時加上 Fig. 4 的干擾。
- **其他參數**：完整的參數表在第 4 節。

網路檔放在：

| 設定 | 路徑（`<n>` = 0～9） |
|---|---|
| Q2 Residual RL | `results/runs/residual_r0_mu0_sig0_lam0.05_fig2q_Q2/seed<n>/checkpoints/step_500000.pt` |
| Q3 Residual RL | `results/runs/residual_r0_mu0_sig0_lam0.05_fig2q_Q3/seed<n>/checkpoints/step_500000.pt` |
| Only RL（Q2 設定） | `results/runs/rl_r0_mu0_sig0_lam0.05_fig2q_Q2rl/seed<n>/checkpoints/step_500000.pt` |
| Only RL（Q3 設定） | `results/runs/rl_r0_mu0_sig0_lam0.05_fig2q_Q3rl/seed<n>/checkpoints/step_500000.pt` |

同一個資料夾裡的 `config.json` 是訓練時用的所有設定。在自己的 Python 程式裡載入：

```python
import json, torch
from rrl.algos import TD3
from rrl.envs import make_env

run = "results/runs/residual_r0_mu0_sig0_lam0.05_fig2q_Q2/seed0"
cfg = json.load(open(f"{run}/config.json"))["cfg"]
env = make_env(residual=True, cfg=cfg)        # residual=True：環境裡會自動加上 π_H；Only RL 用 False
agent = TD3(env.observation_space.shape[0], env.action_space.shape[0], cfg["td3"])
agent.load_state_dict(torch.load(f"{run}/checkpoints/step_500000.pt", weights_only=True))

wins = 0
for i in range(10):
    obs, _ = env.reset(seed=10000 + i)
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(agent.act(obs))   # agent 輸出 RL 的修正量，實際動作 = π_H + 修正量
        done = term or trunc
    wins += info["is_success"]
print(f"success {wins}/10")
```

### 只想重畫圖：一行就好

```bash
./docker/run.sh python scripts/make_figs.py       # 用 repo 裡的結果畫出所有圖到 results/figs/
```

| 檔案 | 內容 |
|---|---|
| `fig2.png` | Fig. 2：Q2、Q3、Only RL 的成功率對訓練步數，跟論文的數位化曲線比 |
| `fig3a.png` | Fig. 3(a)：積木沒轉／有轉時 π_H、Q2、Q3 的成功率 |
| `fig3b.png` | Fig. 3(b)：積木隨機轉 0／±20° 時的學習曲線 |
| `fig3c_Q2.png`、`fig3c_Q3.png` | Fig. 3(c)：不同控制偏差 μ 的學習曲線 |
| `fig4{a,b,c}_success.png` | Fig. 4(a)(b)(c)：成功率對干擾大小 |
| `fig4{a,b,c}_return.png` | Fig. 4(a)(b)(c)：平均回報對干擾大小（論文用的指標；成功就結束、所有回合平均，Q3 不含成功獎勵） |
| `share_Q2.png`、`share_Q3.png` | π_H 和 RL 在任務各階段的出力比例 |

下面第 1～3 節是「從頭訓練、評估、畫圖」的完整流程。全部從頭跑需要很多 CPU 時間，下表是在 i9（同時跑 10～12 個）上的估計：

| 圖 | 要訓練幾個 run | 大約時間 |
|---|---|---|
| Fig. 2 | 30 個（Q2、Q3、Only RL × 10 seed × 500K） | 約 6～8 小時 |
| Fig. 3 | 20 個（Q2、Q3 × 10 seed × 300K） | 約 2～3 小時 |
| Fig. 4 | 300 個（Q2、Q3 × 15 種干擾 × 10 seed × 300K） | 約 1.5～2 天 |

多個 run 一起跑的方法：

```bash
# 把指令一行一行寫進檔案，再用 parallel 同時跑 10 個
nohup ./docker/run.sh bash -c "cd /ws && export OMP_NUM_THREADS=1 && parallel -j 10 < my_cmds.txt" > my_run.log 2>&1 &
tail -f my_run.log
```

- 一定要設 `OMP_NUM_THREADS=1`，不然每個 run 都會搶所有核心，反而更慢。
- 原本跑實驗用的指令檔都在 `results/logs/`，例如 `fig4_cmds.txt`、`fig3.sh`。

每個 run 的結果存在 `results/runs/<設定名稱>/seed<n>/`：

| 檔案 | 內容 |
|---|---|
| `config.json` | 這次用的所有設定 |
| `progress.csv` | 每 5K 步評估 20 回合的成功率、return 等 |
| `checkpoints/step_50000.pt …` | 每 50K 步存一次的網路 |

---

## 1. Fig. 2：Residual RL vs Only RL（積木不轉）

### 1.1 訓練（seed 0～9 各一次，各 500K 步）

```bash
Q="--set hand_controller.goal_error=0.009 --lr 1e-4 --expl-noise 0.03 --target-noise 0.05 --set env.terminate_on_success=true"
for s in 0 1 2 3 4 5 6 7 8 9; do
  # Q2 Residual RL
  echo "python scripts/train.py --algo residual --rot 0 --steps 500000 $Q --actor-reg 0.1 --bonus 0   --set 'td3.q_clip=[-50, 0]'   --seed $s --tag _fig2q_Q2"
  # Q3 Residual RL
  echo "python scripts/train.py --algo residual --rot 0 --steps 500000 $Q --actor-reg 0.1 --bonus 0.5 --set 'td3.q_clip=[-50, 0.5]' --seed $s --tag _fig2q_Q3"
  # Only RL（Q2 的設定，但沒有 π_H，也不懲罰修正量）
  echo "python scripts/train.py --algo rl       --rot 0 --steps 500000 $Q --actor-reg 0   --bonus 0   --set 'td3.q_clip=[-50, 0]'   --seed $s --tag _fig2q_Q2rl"
done > fig2_cmds.txt
# 再用上面的 parallel 指令跑 fig2_cmds.txt
```

### 1.2 畫圖

```bash
./docker/run.sh python scripts/make_figs.py        # -> results/figs/fig2.png
```

- 曲線來自訓練途中的評估：每 5K 步評估 20 回合，存在各 run 的 `progress.csv`，10 個 seed 平均，色帶是 95% 信賴區間。
- π_H 的水平線，以及論文的數位化曲線，分別讀自 `results/fig2/reeval_summary_q10.csv` 和 `results/fig2/paper_fig2_digitized.csv`。
- （選用）每個存檔各重新評估 100 回合：
  ```bash
  ./docker/run.sh python scripts/reeval_fig2.py --tag _fig2q --n 100   # -> results/fig2/reeval_summary.csv
  ```
  要用新的結果畫 π_H 那條線，把 `reeval_summary.csv` 複製成 `reeval_summary_q10.csv` 再畫。

## 2. Fig. 3：積木各自轉 0／±20°，以及控制偏差 μ

論文的 Fig. 3 是真機實驗，這裡是模擬替代版。

### 2.1 (a)(b)：兩塊立木每回合各自隨機轉 0°、+20° 或 −20°

**訓練**（10 個 seed × 300K 步）：

```bash
ROT="--set 'env.rot_choices=[0.0, 0.3490659, -0.3490659]'"
for s in 0 1 2 3 4 5 6 7 8 9; do
  echo "python scripts/train.py --algo residual --steps 300000 $Q --actor-reg 0.1 --bonus 0   --set 'td3.q_clip=[-50, 0]'   $ROT --seed $s --tag _fig3"
  echo "python scripts/train.py --algo residual --steps 300000 $Q --actor-reg 0.1 --bonus 0.5 --set 'td3.q_clip=[-50, 0.5]' $ROT --seed $s --tag _fig3q3"
done > fig3_cmds.txt
```

（`$Q` 跟第 1.1 節一樣。）

**評估**：9 種角度組合 × 每個存檔 50 回合（200K／250K／300K 三個存檔）。

```bash
./docker/run.sh python scripts/eval_fig3.py --tag _fig3      # -> results/fig3/eval.csv（Q2 和 π_H）
./docker/run.sh python scripts/eval_fig3.py --tag _fig3q3    # -> results/fig3/eval_fig3q3.csv（Q3）
./docker/run.sh python scripts/check_fig3.py                 # π_H 在固定角度下的成功率（可行性檢查）
```

### 2.2 (c)：控制偏差 μ

(c) 直接用 Fig. 4(c) 那批訓練（σ = 0.05，μ = 0～0.2）的學習曲線，所以先照第 3 節跑完 Fig. 4(c) 的訓練。

### 2.3 畫圖

```bash
./docker/run.sh python scripts/export_fig3_json.py   # 整理成 results/fig3/fig3.json
./docker/run.sh python scripts/make_figs.py          # -> fig3a.png、fig3b.png、fig3c_Q2.png、fig3c_Q3.png
```

`export_fig3_json.py` 要讀 `results/fig4/eval.csv`（π_H 在各 μ 的值），所以要先跑第 3.2 節的評估。

## 3. Fig. 4：三種干擾，各 10 個 seed × 300K 步

| 子圖 | 干擾 | 取值 |
|---|---|---|
| (a) | 立木隨機旋轉 `--rot` | 0.05、0.1、0.15、0.2、0.25、0.3 rad |
| (b) | 控制雜訊 `--sigma`（μ = 0） | 0.01、0.025、0.05、0.075、0.1 |
| (c) | 控制偏差 `--mu`（σ = 0.05） | 0、0.05、0.1、0.15、0.2 |

r = 0 那一點用的是 Fig. 2 的 Q2、Q3。

### 3.1 訓練

`results/logs/fig4_cmds.txt`（Q2）和 `results/logs/fig4q3_cmds.txt`（Q3）各 150 行，就是全部的指令，可以直接拿來跑：

```bash
nohup ./docker/run.sh bash -c "cd /ws && export OMP_NUM_THREADS=1 && parallel -j 10 < results/logs/fig4_cmds.txt" > fig4.log 2>&1 &
```

其中一行長這樣，(b)(c) 是把 `--rot` 換成 `--sigma` 或 `--mu ... --sigma 0.05`：

```bash
python scripts/train.py --algo residual --steps 300000 $Q --actor-reg 0.1 --bonus 0 --set 'td3.q_clip=[-50, 0]' --tag _fig4 --seed 0 --rot 0.05
```

### 3.2 評估

```bash
./docker/run.sh python scripts/eval_fig4.py --tag _fig4      # Q2 和 π_H -> results/fig4/eval.csv
./docker/run.sh python scripts/eval_fig4.py --tag _fig4q3    # Q3        -> results/fig4/eval_fig4q3.csv
```

- 200K／250K／300K 三個存檔各評估 100 回合，回合設定跟訓練時一樣：最多 50 步，成功就結束。每回合記下成功與否和回報。
- **成功率**：所有回合裡成功的比例。
- **平均回報**：所有回合（成功和失敗）的回報平均，對應論文 Fig. 4 的縱軸。
  - Q2 和 Q3 只差在訓練時有沒有成功獎勵，所以畫圖時會把 Q3 的成功獎勵扣掉（回報 − 0.5 × 成功），三者用同一套分數比。
  - 不扣的話，Q3 每個點會再高約 0.45。
- r = 0 時 π_H 的平均回報是 −5.8，跟論文一樣。

### 3.3 畫圖

```bash
./docker/run.sh python scripts/export_fig4_json.py   # -> results/fig4/fig4.json
./docker/run.sh python scripts/make_figs.py          # -> fig4{a,b,c}_success.png、fig4{a,b,c}_return.png
```

論文 Fig. 4 的數位化數值放在 `results/fig4/paper_fig4_digitized.json`，可以拿來對照。

## 4. 選 π_H、Q2 或 Q3，跑訓練好（500K）的模擬

```bash
# 跑 20 回合，印出每回合成功與否和最後的成功率（不需要螢幕）
./docker/run.sh python scripts/run_policy.py --policy pih --episodes 20
./docker/run.sh python scripts/run_policy.py --policy Q2  --seed 0 --episodes 20
./docker/run.sh python scripts/run_policy.py --policy Q3  --seed 0 --episodes 20

# 開 MuJoCo 視窗即時看（需要螢幕）
./docker/run.sh python scripts/run_policy.py --policy Q2 --view

# 錄成影片
./docker/run.sh env MUJOCO_GL=egl python scripts/run_policy.py --policy Q3 --episodes 5 --video results/videos/q3.mp4

# 左右並排：左 π_H、右 Q2，同樣的起點
./docker/run.sh env MUJOCO_GL=egl python scripts/play.py \
  results/runs/residual_r0_mu0_sig0_lam0.05_fig2q_Q2/seed0/checkpoints/step_500000.pt \
  --video results/videos/pih_vs_q2.mp4 --episodes 5
```

| 參數 | 意思 | 預設 |
|---|---|---|
| `--policy` | `pih`（π_H 自己做）、`Q2`、`Q3`、`Q2rl`／`Q3rl`（Only RL） | 必填 |
| `--seed` | 用 10 個訓練好的網路中的哪一個（0～9）。π_H 沒有網路，這個參數沒作用 | 0 |
| `--step` | 用哪個存檔：50000～500000，每 50K 一個 | 500000 |
| `--episodes` | 跑幾回合 | 10 |
| `--ep-seed` | 第一回合的隨機種子，第 i 回合用 `ep_seed + i`。三種方法用同一個值，起點就一樣，可以直接比 | 10000 |
| `--rot` `--mu` `--sigma` | 測試時加上 Fig. 4 的干擾，看網路扛不扛得住 | 0 |
| `--view` / `--video 檔名` | 開視窗看／錄影片 | 只印文字 |
| `--speed` | 開視窗時的播放速度，1 = 實際速度（10 Hz） | 0.5 |

- **一回合怎麼算**：一回合最多 50 步（10 Hz），成功就提早結束。
- **成功的條件**（三個都要符合）：
  - 方塊離目標 < 1 cm；
  - 傾斜 < 0.17 rad；
  - 兩邊的立木被推動 < 15 mm。
- **回報要注意的地方**：Q3 的 return 包含成功時的 +0.5 獎勵，所以數字會比 Q2 好看一點，兩者不能直接比。

## 5. π_H 和 RL 的分工

```bash
./docker/run.sh python scripts/analyze_share.py   # Q2、Q3 500K × 10 seed × 30 回合，逐步記錄 -> results/share/steps.csv
./docker/run.sh python scripts/make_figs.py       # -> share_Q2.png、share_Q3.png
```

- 每一步 π_H 和 RL 各輸出一個三維的位移指令，兩者相加就是實際的動作。
- 計算方式：RL 的比例 = |RL| ÷（|π_H| + |RL|）。
- 依手上方塊離目標的高度分段計算，並把同一個向量拆成水平 (x, y) 和垂直 (z) 兩部分來看。

## 6. 資料夾說明

| 路徑 | 內容 |
|---|---|
| `rrl/envs/` | Gymnasium 環境（`block_insert.py`）、Residual 和控制雜訊的 wrapper |
| `rrl/controllers/` | π_H（P 控制器） |
| `rrl/algos/` | TD3 |
| `configs/base.yaml` | 所有預設參數（場景、獎勵、TD3）；用 `--set 鍵=值` 覆寫 |
| `assets/` | MuJoCo 場景（Sawyer 手臂 + 三塊方塊） |
| `scripts/train.py` | 訓練；所有參數見 `HOWTO.md` |
| `scripts/make_figs.py` | 畫所有圖 |
| `scripts/run_policy.py` | 選 π_H／Q2／Q3 跑模擬 |
| `results/runs/` | 只附 Fig. 2、3、4 用到的 run：`config.json`、`progress.csv`；Q2、Q3、Only RL 另外附 `step_500000.pt`（Fig. 2 的 run） |
| `results/fig2`、`fig3`、`fig4`、`share` | 評估結果（csv／json），重畫圖用 |
| `results/figs/` | 畫好的圖 |
| `results/logs/` | 原始實驗的指令檔 |
| `HOWTO.md` | 更詳細的操作說明（所有訓練參數、改場景） |
| `REPORT.md`、`PLAN.md` | 實驗紀錄、跟論文的差異、調參過程 |

**其他存檔沒有附上**：其他步數的存檔、Fig. 3／Fig. 4 的網路都沒附，因為全部有 6 GB。要用的話，照上面的步驟重新訓練。
