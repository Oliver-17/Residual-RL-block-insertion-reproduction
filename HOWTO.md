# 自己跑模擬：操作說明

所有指令都在 `~/residualrl_ws` 底下打。程式跑在 Docker 容器裡，容器內的 `/ws` 就是這個資料夾。

```bash
cd ~/residualrl_ws
./docker/run.sh                          # 進入容器的命令列（打 exit 離開）
./docker/run.sh python scripts/xxx.py    # 或者：只在容器裡跑一個指令，跑完就離開
```

---

## 1. 先看看場景（需要有螢幕，也就是坐在桌機前）

```bash
./docker/run.sh python scripts/view_scene.py     # 打開 MuJoCo 視窗，可以用滑鼠轉視角
```

## 2. 訓練一次

最基本的指令：

```bash
./docker/run.sh python scripts/train.py --algo residual --seed 0 --steps 300000
```

這樣跑的是 `configs/base.yaml` 的**預設值**（rlkit 的 TD3 預設），**不是 Q2**。要跑 Q2 或 Q3，請照下一節加參數。

### 2.1 Q2（復現用）和 Q3（改進）完整指令

```bash
# Q2：積木不轉，seed 0，300K 步
./docker/run.sh python scripts/train.py --algo residual --seed 0 --steps 300000 \
  --set hand_controller.goal_error=0.009 --lr 1e-4 --expl-noise 0.03 --target-noise 0.05 \
  --actor-reg 0.1 --bonus 0 --set env.terminate_on_success=true --set 'td3.q_clip=[-50, 0]' \
  --tag _my_Q2

# Q3：把 --bonus 0 改成 --bonus 0.5，q_clip 上限 0 改成 0.5
./docker/run.sh python scripts/train.py --algo residual --seed 0 --steps 300000 \
  --set hand_controller.goal_error=0.009 --lr 1e-4 --expl-noise 0.03 --target-noise 0.05 \
  --actor-reg 0.1 --bonus 0.5 --set env.terminate_on_success=true --set 'td3.q_clip=[-50, 0.5]' \
  --tag _my_Q3
```

- 只跑純 RL（Only RL）：把 `--algo residual` 改成 `--algo rl`，並用 `--actor-reg 0`。
- 跑一次 300K 步：單獨跑每秒約 130～200 步，大約 25～40 分鐘。

### 2.2 常用參數

| 參數 | 意思 | Q2 / Q3 的值 | 預設 |
|---|---|---|---|
| `--algo` | `residual`（π_H + RL）或 `rl`（純 RL） | residual | residual |
| `--seed` | 隨機種子：網路初始值、起點、雜訊 | 0～9 | 0 |
| `--steps` | 總共訓練幾步 | 300000（Fig. 2 是 500000） | 500000 |
| `--rot` | 立木隨機旋轉 r（rad），Fig. 4(a) | 0 | 0 |
| `--sigma` | 控制雜訊的標準差，Fig. 4(b) | 0 | 0 |
| `--mu` | 控制偏差，Fig. 4(c) | 0 | 0 |
| `--lr` | 學習率（演員和評論家一起改） | 1e-4 | 1e-3 |
| `--expl-noise` | 探索雜訊 | 0.03 | 0.1 |
| `--target-noise` | 目標雜訊 | 0.05 | 0.2 |
| `--actor-reg` | 懲罰太大的修正量 | 0.1 | 0 |
| `--bonus` | 成功獎勵（Q3 搭配「成功就結束」時只給一次） | 0 / 0.5 | 0 |
| `--eval-every` / `--eval-episodes` | 訓練途中多久評估一次、每次幾回合 | 5000 / 20 | 5000 / 20 |
| `--tag` | 加在資料夾名稱後面，用來區分不同實驗 | 自己取 | 無 |
| `--set 鍵=值` | 改 `configs/base.yaml` 裡的任何一項，可以重複用 | 見上 | |

`--set` 的例子：

```bash
--set env.terminate_on_success=true            # 成功就結束
--set 'td3.q_clip=[-50, 0]'                    # 限制評論家的目標值
--set hand_controller.goal_error=0.009         # π_H 的瞄準誤差 e = 9 mm
--set 'env.rot_choices=[0.0, 0.3490659, -0.3490659]'   # Fig. 3：每塊積木各自轉 0 / ±20°
--set env.success_disp=0.015                   # 成功時立木位移的門檻
--set scene.gap=0.034                          # 縫寬（改 scene 後要重建場景，見第 6 節）
```

### 2.3 結果存在哪裡

```
results/runs/residual_r{rot}_mu{mu}_sig{sigma}_lam0.05{tag}/seed{n}/
    config.json      # 這次用的所有設定（之後評估、錄影片都會讀這個檔）
    progress.csv     # 每 5000 步一行：成功率、return、倒下比例、Q 值……
    checkpoints/     # 每 50K 步存一次網路 step_50000.pt ...
    final.pt         # 最後的網路
```

訓練時畫面會一直印出 `step ... eval return ... success ...`，這就是訓練途中評估的結果。

## 3. 一次跑很多個（多個 seed，或多個設定）

把每個指令寫成一行，存到一個檔案裡，再用 `parallel` 同時跑：

```bash
for s in 0 1 2 3 4 5 6 7 8 9; do
  echo "python scripts/train.py --algo residual --seed $s --steps 300000 --tag _my_Q2 \
    --set hand_controller.goal_error=0.009 --lr 1e-4 --expl-noise 0.03 --target-noise 0.05 \
    --actor-reg 0.1 --bonus 0 --set env.terminate_on_success=true --set 'td3.q_clip=[-50, 0]'"
done > my_cmds.txt

nohup ./docker/run.sh bash -c "cd /ws && export OMP_NUM_THREADS=1 && parallel -j 10 < my_cmds.txt" > my_run.log 2>&1 &
tail -f my_run.log      # 看進度（Ctrl+C 只會停止 tail，不會停止訓練）
```

- `-j 10` 表示同時跑 10 個。這台 i9 同時跑 10～12 個時，CPU 差不多就滿了，總共約每秒 1000 步。
- 一定要加 `OMP_NUM_THREADS=1`，不然每個 run 都會搶所有 CPU 核心，反而變慢。
- 加了 `nohup … &` 之後，關掉終端機訓練也會繼續跑。

現成的範例在 `results/logs/`：`fig4.sh`、`fig3.sh`、`fig3q3.sh`、`fig4_cmds.txt`。

## 4. 評估：算成功率

| 要評估什麼 | 指令 | 輸出 |
|---|---|---|
| π_H 自己做 | `python scripts/eval_hand.py --skip-gains --no-video` | `results/phase3/pi_h_eval.csv` |
| Fig. 2 的存檔，每個 100 回合 | `python scripts/reeval_fig2.py --tag _my_Q2 --n 100` | `results/fig2/reeval_summary.csv` |
| Fig. 4 全部 | `python scripts/eval_fig4.py --tag _fig4q3` | `results/fig4/eval_fig4q3.csv` |
| Fig. 3 的 9 種角度 | `python scripts/eval_fig3.py --tag _fig3q3` | `results/fig3/eval_fig3q3.csv` |

以上都是在 `./docker/run.sh` 後面接 `python ...`。

## 5. 看訓練好的網路動起來

```bash
# 即時視窗（需要螢幕），一直播到你關掉視窗
./docker/run.sh python scripts/play.py results/runs/<run 名稱>/seed0/final.pt

# 錄影片：左邊 π_H、右邊 Residual，起點相同
./docker/run.sh env MUJOCO_GL=egl python scripts/play.py \
  results/runs/<run 名稱>/seed0/checkpoints/step_300000.pt --video results/videos/my.mp4 --episodes 6

# Fig. 3：指定兩塊積木的角度（每回合輪流），並加上從上往下看的畫面
./docker/run.sh env MUJOCO_GL=egl python scripts/play.py \
  results/runs/residual_r0_mu0_sig0_lam0.05_fig3/seed6/checkpoints/step_300000.pt \
  --video results/videos/my_push.mp4 --seeds 90000,90001 --yaw "20,0;20,20" --top
```

其他參數：`--rot`、`--mu`、`--sigma` 可以用跟訓練時不同的干擾來測試。

## 6. 改場景（積木大小、縫寬、斜度）

1. 編輯 `configs/base.yaml` 裡的 `scene:` 區塊。
2. 重新產生場景和初始姿勢：
   ```bash
   ./docker/run.sh python scripts/build_scene.py
   ./docker/run.sh python scripts/make_home.py
   ./docker/run.sh python scripts/test_scene.py      # 檢查場景沒問題
   ```
3. **改完場景，之前的訓練結果就不能直接比較了。** 建議先用 `eval_hand.py` 看 π_H 的成功率變多少。

`env:`（獎勵、成功門檻、回合長度）和 `td3:`（網路、學習率）的項目可以直接用 `--set` 改，不用重建場景。

## 7. 建議的練習順序

1. `view_scene.py`：看場景長什麼樣子。
2. 用 Q2 指令跑 1 個 seed，`--steps 50000`（大約 5 分鐘），看畫面上的成功率怎麼變化。
3. 用 `play.py` 錄影片，看它學到什麼。
4. 改一個參數，例如 `--expl-noise 0.1` 或 `--rot 0.2`，加上不同的 `--tag`，跟第 2 步比較。
5. 確定要正式比較時，再用第 3 節的方法跑 10 個 seed。
