# Reproducing "Residual Reinforcement Learning for Robot Control" (arXiv 1812.03201) in simulation

Goal: reproduce the trends of Fig. 2 (left) and Fig. 4 (a)(b)(c); later extended with a sim stand-in of the real-world Fig. 3. The authors released no code, so the
block-insertion environment is rebuilt from the paper's text with MuJoCo 3 + Gymnasium + PyTorch (own TD3).

## Status

| Phase | Content | Gate | Status |
|---|---|---|---|
| 0 | Docker image (`docker/`), menagerie Sawyer | G0: viewer opens, EGL renders | **passed** |
| 1 | MJCF scene (`assets/`, generated from `configs/base.yaml`) | G1: `scripts/test_scene.py` | **passed** |
| 2 | Gymnasium env, reward (eq. 6), rotation noise, control-noise wrapper (eq. 8) | G2: `scripts/test_env.py` | **passed** |
| 3 | Hand-engineered controller pi_H | G3: `scripts/eval_hand.py` | **passed** |
| 4 | TD3 + residual wrapper, Pendulum check, pilot run, Fig. 2 | G4: Fig. 2 (left) reproduced in trend | **passed** (2026-12-28, config Q2; see "Final Fig. 2 configurations") |
| 5 | Experiments: Fig. 2 (Q2/Q3 + Only RL, 40 runs), Fig. 4 (150 runs), Fig. 3 stand-in (20 runs) | | **done** (2026-12-29) |
| 6 | Plots + comparison report | | **done**: REPORT.md (繁體中文) + web page |
| 7 | (optional) sim-to-sim version of Fig. 5 | | |

## Usage

```bash
./docker/run.sh python scripts/view_scene.py          # interactive viewer
./docker/run.sh python scripts/build_scene.py         # after editing configs/base.yaml 'scene'
./docker/run.sh python scripts/make_home.py           #   ... then regenerate the home keyframe
./docker/run.sh python scripts/test_scene.py          # gate G1
./docker/run.sh python scripts/render_snapshot.py     # PNGs in results/snapshots/
```

## Our assumptions (not in the paper)

1. Geometry (current, 2026-12-16): all three blocks 3 x 4 x 12 cm, 60 g. The standing blocks are identical
   and placed the same way round, with the whole top sloped (8 mm drop over 3 cm, 15 deg), like the paper's
   Fig. 2 render. Gap 3.4 cm (2 mm clearance per side; 1 mm until 2026-12-16, round a). Hand start: home + U(+-4 cm) in x/y. pi_H is a plain
   P controller (hand_controller.mode: direct). This gives pi_H 32 % success / return -5.7 at r = 0
   (paper: ~35 % / -5.8); see results/pih/sweep_slope_same.csv, sweep_slope.csv, sweep_chamfer.csv and
   results/snapshots/slope_same_compare.png. The 15 deg slope is below the friction angle (21.8 deg), so it
   does not guide the block in (G1 test 6 fails by design). Earlier history below.
   Old: Geometry: standing blocks 4 x 4 x 7 cm, 50 g, **no chamfer** (an orange strip on the top inner edge
   marks the orientation instead); gap 3.4 cm; held block 3 x 4 x 12 cm (2 mm clearance per side; 1 mm until 2026-12-15, changed because residual TD3 could not learn at 1 mm and the paper only says "a sufficiently large gap" - see results/gap/pi_h_vs_gap.csv);
   friction 0.4. With the paper's chamfered corner, a straight-down insertion simply shoved rotated
   blocks aside (100 % success even at r = 0.3), leaving nothing for residual RL to learn. Without it,
   straight-down insertion succeeds 100 % at r = 0, 82 % at r = 0.15, 34 % at r = 0.3.
   Friction was chosen so that a gentle or low push slides a block while a push near the top or a
   fast hit tips it over (with mu < a/h a block slides first; a = half thickness, h = push height).
2. Standing blocks: slide x, slide y, tilt about y (paper's 3 DOF) **plus slide z**, which a block needs
   to tip over its bottom edge. Rotation noise will be applied as a fixed initial yaw of the block body.
3. Cartesian position control = mocap weld on the hand (as in the authors' lab's multiworld Sawyer envs);
   arm bodies use gravity compensation; the arm's joint actuators are removed.
4. Menagerie's Sawyer has no gripper: a simple parallel gripper was added (`assets/sawyer/sawyer.xml`).
   The held block is welded to the hand by default (`grasp_weld`); switch the weld off for a friction grasp.
5. Robot base on a 0.9 m pedestal, table top 0.75 m, platform top 0.77 m, gap centred at (0.70, 0).
6. Observation: positions are relative to the goal (x10); the F/T reading is an idealised contact
   wrench (sum of contact forces on gripper + held block, averaged over the 0.1 s control step), because
   MuJoCo's wrist force sensor was dominated by the arm's own inertia under mocap control.
7. Control: 10 Hz, action = hand displacement of up to 2 cm per step in each axis, horizon 50 steps (5 s);
   the hand target is kept in a box around the task and at most 5 mm below the goal height.
8. Reward eq. (6) with |theta| capped at 90 deg and **lambda = 0.05**, chosen with
   `scripts/tune_lambda.py` (results/lambda/). pi_H's trajectories do not depend on lambda, so one batch
   of rollouts gives the return for any lambda: -(D + lambda T). Criteria and outcome:
   - pi_H's return decreases monotonically with r, sigma and mu (as the paper's Fig. 4 curves): lambda <= 0.05
   - knocking a block over costs about as much as not trying (hovering): 0.79x at 0.05, 1.5x at 0.1,
     14x at 1.0. With lambda = 1, "do nothing" was far cheaper than "try and fail".
   - success (-0.31) stays far better than a fallen block (-4.5).
   lambda = 0.1 is the runner-up; the Phase 4 pilot can compare 0.05 vs 0.1 with actual learning.
9. Control noise (eq. 8) is added in normalised action units (1.0 = 2 cm) to all three axes.
10. pi_H: two-phase Cartesian P controller on the measured end-effector position (align in x/y within
   3 mm while above the blocks, then go to the goal), kp = 0.5. Results in results/phase3/pi_h_eval.csv:
   100 % at r = 0, 44 % at r = 0.3; 97 % at mu = 0 -> 0 % at mu >= 0.15 (sigma = 0.05).
11. Lambda was re-tuned (item 8). With lambda = 1, pi_H's return under bias was not monotonic
   (mu = 0.1: -38.6, mu = 0.2: -7.6); with lambda = 0.05 it is: -0.42, -0.82, -3.63, -5.94, -6.91.
12. Standing blocks must stay in place (2026-12-16). Pilot 11 showed Only RL reaching 100% by shoving a
   standing block ~4 cm aside and dropping in; the paper's task keeps the blocks "upright and in their
   original positions" (Sec. III) and counts success only if they "ended in the correct position" (Fig. 3).
   Success now also needs both standing blocks within 5 mm (horizontal) of their start, and the reward
   gets eq. (7)'s term -mu ||X_g - X_t|| (horizontal, both blocks, capped at 10 cm). eq. (7)'s yaw term
   (beta) is left out: the start yaw is randomised, so the "desired" yaw is ambiguous. mu chosen with
   scripts/tune_mu.py (results/mu/summary.csv). pi_H baseline re-run: results/phase3/pi_h_eval.csv
   (old ones kept as pi_h_eval_gap1mm.csv and pi_h_eval_gap2mm_nodisp.csv).
13. Success threshold on block displacement 5 mm -> 15 mm (2026-12-16). In Fig. 2 round a (1 mm clearance)
   many insertions squeezed a block 5-15 mm; knock/shove cases are > 25 mm. Report results at both 5 and 15 mm.
14. Success bonus b (2026-12-16, NOT in the paper): + b per step while the success test holds
   (env.reward_bonus, train.py --bonus; 0 = paper's reward). Rounds a/b (no bonus) showed residual RL
   stopping ~2 cm short: with lambda 0.05 / mu 1 that was only ~0.4 worse than inserting, so trying paid off
   only if the knock risk was < 6% (scripts/tune_bonus.py, results/bonus/summary.csv). Same reward for all methods.
15. Keep-out walls (2026-12-17, NOT in the paper; the paper gives no workspace): while the held block's bottom
   is below the standing blocks' top, its centre must stay within +-5.2 cm (x) / +-2 cm (y) of the task centre
   (env.keepout_halfwidth). In round c, Only RL parked the block beside the standing blocks at the workspace
   edge (obstacle local optimum of the distance reward). Checked: pi_H (41%) and a trained residual policy
   (100%) are unchanged; the round-c Only RL policies can no longer go below the blocks' top.
16. ~~Environment FROZEN after Fig. 2 round d~~ - unfrozen by the user on 2026-12-17 to get a Fig. 2 closer to the
   paper. From then on the target was the Residual RL curve only (Only RL was later run again for completeness).
17. pi_H goal-estimate error e (2026-12-17, NOT in the paper): each episode pi_H aims at goal + U(-e, e) in x and y
   (hand_controller.goal_error, drawn at reset by the Residual wrapper; the agent sees the true state, not e).
   e = 9 mm. Why: with e = 0 pi_H's only flaw was descending before it was aligned, which "align first" fixes
   100%; the residual learned that one move in < 50K steps and every seed flipped 0 <-> 100%. With e the fix
   depends on the state (pull harder towards the true goal), so learning is gradual and success per checkpoint
   takes intermediate values. pi_H alone: 38% (100 eval episodes), paper ~33%. Screening: results/fig2/screen*.csv.
18. TD3 hyperparameters for residual RL (NOT rlkit defaults): exploration noise 0.03 (default 0.1), target noise
   0.05 / clip 0.125 (0.2 / 0.5), actor_reg 0.1 (L2 on the residual, default 0), lr 1e-4 for actor and critic
   (1e-3). Only RL uses the same but actor_reg 0 (an L2 on the full action would mean "do not move").
   Pilots A-D (results/fig2/history.json): smaller bonus -> stop short; exploration 0.1 -> a seed collapses;
   lr 1e-4 -> slowest and smoothest. R2 (Q2 with rlkit defaults except lr) is stable too but reaches 92% by 50K.
19. terminate_on_success (2026-12-26, NOT in the paper): the episode ends the step the success test holds
   (env.terminate_on_success). With a fixed 50-step horizon and a per-step bonus the value of success kept
   growing (Q up to 10-14, spikes to 124) and seeds collapsed late; ending at success bounds the return.
   pi_H's success is the same with and without it (33% / 33%, 100 episodes).
20. Critic target clipping q_clip (2026-12-27, NOT in TD3): y = clip(r + gamma (1 - done) min Q', lo, hi), with
   [lo, hi] the range the return can take: lo = -50 (worst step about -0.48, / (1 - 0.99)), hi = 0 without a bonus
   (every reward <= 0 when the episode ends at success), 0.5 with a one-time bonus of 0.5, 20 with a per-step bonus
   0.2 and no termination. Also available: td3.critic_loss huber (Q4). Results (3 seeds x 500K): clip alone (Q1)
   and termination alone (T1, T2) still collapse; termination + clip (Q2, Q3) do not; Huber (Q4) 1 collapse.
21. Success measured without exploration noise (deterministic policy). Checked 2026-12-28
   (scripts/reeval_noisy.py, results/fig2/reeval_noisy.csv): with noise 0.1 on the policy output pi_H drops to 25%
   but trained Q2 policies stay at ~90%, so evaluation noise does not explain the paper's 74% plateau.
22. Fig. 3 stand-in (2026-12-29, NOT in the paper's sim): env.rot_choices = list of yaws (rad); at every reset each
   standing block independently gets one of them (paper Sec. VI-B real world: straight / +20 / -20 deg).
   reset(options={"yaw": deg or [left, right]}) fixes the yaw for evaluation. The hand cannot rotate (paper sim: a
   Cartesian position controller), so with 2 mm clearance only yaw <= ~6 deg leaves room for a straight insertion;
   at +-20 deg only the straight/straight combination (1/9) is insertable without pushing the blocks.

## Fig. 2 rounds (r = 0, 500K steps; re-evaluated with scripts/reeval_fig2.py, 100 episodes per 50K checkpoint)
| round | setting | pi_H | residual combo @500K | Only RL | files |
|---|---|---|---|---|---|
| a | 1 mm, 5 mm thr, no bonus, 3 seeds | 31% | 67% (15 mm thr), flips 0<->100%, 53% "stop short" | 0% | results/fig2/reeval_*_a.csv |
| b | 2 mm, 15 mm thr, no bonus, 3 seeds | 41% | 0%, 62% "stop short" | 0% | reeval_*_b.csv |
| c | + bonus b=0.5, 5 seeds | 41% | 99% (98% already at 50K) | 0% (parks beside blocks) | reeval_*_c.csv |
| d | + keep-out walls, b in {0.2, 0.5}, 5 seeds each | 41% | b=0.5: 78% (mean over 50K-500K 39-99%, seeds flip 0<->100%); b=0.2: 66% (27-95%) | 0% (hovers on the walls' top, ~12-14 cm from goal) -> stop rule: accepted, documented | reeval_*_d.csv |
| D1 | e 9 mm, b 0.2/step, walls, lr 1e-4, 10 seeds | 38% | 77% (86% at 250K, 58% at 450K); 6/10 seeds collapse at least once after 100K; Q up to 124 | 0% | reeval_summary_full.csv |
| T1 / T2 | D1 + terminate_on_success, b 0 / 0.5 once, 3 seeds | 38% | T1 63% (1 seed collapses), T2 33% (Q diverges to 1372 in 2 seeds) | - | reeval_summary_t.csv |
| Q1-Q4 | Q1 D1 + clip [-50, 20]; Q2 T1 + clip [-50, 0]; Q3 T2 + clip [-50, 0.5]; Q4 D1 + Huber; 3 seeds | 38% | Q1 63% (2 seeds collapse), Q2 94%, Q3 99%, Q4 90% (1 collapse) | - | reeval_summary_q.csv |
| R2 | Q2 with rlkit TD3 defaults (expl 0.1, target 0.2, actor_reg 0; lr 1e-4), 3 seeds | 38% | 99% (92% already at 50K) | - | reeval_summary_r.csv |
| **Q2** | **reproduction**: 10 seeds | 38% | 71 / 81 / 93 / 84 / 96% at 50 / 100 / 200 / 300 / 500K; no seed below 10% after 100K | 0% (10 seeds) | reeval_summary_q10.csv |
| **Q3** | **our improvement**: 10 seeds | 38% | 74 / 91 / 97 / 98 / 90% at 50 / 100 / 200 / 300 / 500K (one seed 16% at 500K) | 0% (10 seeds) | reeval_summary_q10.csv |

Paper (digitized, results/fig2/paper_fig2_digitized.csv): residual 33 / 28 / 37 / 53 / 68 / 74%, Only RL 0 -> 42% at 500K.
Matches: residual >> pi_H and >> Only RL, gradual improvement. Does not match: our residual rises faster and ends
higher (~95% vs 74%; cause unknown), and our Only RL never succeeds (paper 42%).
Summary web page (all settings, parameters and interactive curves): claude.ai artifact "Residual RL 重現：設定與實驗紀錄".

## Final Fig. 2 configurations (r = 0, 500K steps, 10 seeds; configs/base.yaml + these overrides)

Common: `--rot 0 --steps 500000 --lr 1e-4 --expl-noise 0.03 --target-noise 0.05 --set env.terminate_on_success=true`
(base.yaml already has the slope-8 mm blocks, 2 mm clearance, walls, 15 mm displacement threshold).

| config | algo | extra arguments |
|---|---|---|
| Q2 residual (reproduction) | residual | `--set hand_controller.goal_error=0.009 --bonus 0 --set 'td3.q_clip=[-50, 0]' --actor-reg 0.1 --tag _fig2q_Q2` |
| Q2 Only RL | rl | `--bonus 0 --set 'td3.q_clip=[-50, 0]' --actor-reg 0 --tag _fig2q_Q2rl` |
| Q3 residual (improvement) | residual | `--set hand_controller.goal_error=0.009 --bonus 0.5 --set 'td3.q_clip=[-50, 0.5]' --actor-reg 0.1 --tag _fig2q_Q3` |
| Q3 Only RL | rl | `--bonus 0.5 --set 'td3.q_clip=[-50, 0.5]' --actor-reg 0 --tag _fig2q_Q3rl` |

Re-evaluation: `python scripts/reeval_fig2.py --tag _fig2q --n 100` (OMP_NUM_THREADS=1). Curves for the web page:
`python scripts/export_history_json.py` -> results/fig2/history.json.

## Fig. 4 (Q2 config, 10 seeds x 300K steps per point; 2026-12-28/29)

Runs: `results/logs/fig4.sh` (150 runs, tag `_fig4`; r = 0 reuses the Fig. 2 Q2 runs). 300K is our choice (the paper
does not state the training length; Fig. 2 curves are flat after ~200-300K). Evaluation: `scripts/eval_fig4.py`
(checkpoints 200/250/300K, 10 seeds x 100 episodes, pi_H = zero residual) -> results/fig4/eval.csv;
`scripts/export_fig4_json.py` -> results/fig4/fig4.json.

| panel | pi_H success | Residual success (mean of 3 checkpoints) | vs paper |
|---|---|---|---|
| (a) r 0 -> 0.3 | 32 -> 5% | 90-95% up to r = 0.2, 71% at 0.25, 58% at 0.3 | trend matches; our residual drops at large r (paper's pi_H barely changes with r: our 2 mm clearance makes rotation much harder) |
| (b) sigma 0.01 -> 0.1 | 32-34% (flat) | 89-96% | residual matches; our pi_H does not degrade (P controller re-corrects every step) |
| (c) mu 0 -> 0.2 | 34 -> 12% | 96-98% | matches |

Returns are not comparable in size to the paper (terminate_on_success -> variable episode length).

Q3 version (2026-12-30): `results/logs/fig4q3.sh` (150 runs, tag `_fig4q3`; r = 0 reuses the Fig. 2 Q3 runs),
`scripts/eval_fig4.py --tag _fig4q3` -> results/fig4/eval_fig4q3.csv; fig4.json holds it as method "residual_q3".
Q3 residual success (mean of 3 checkpoints): (a) 96 / 93 / 95 / 92 / 87 / 74 / 59%, (b) 89 / 98 / 97 / 93 / 92%,
(c) 97 / 93 / 93 / 96 / 98%: within +-5 points of Q2 everywhere; the bonus does not help at large r (worst seed at
r = 0.25: Q3 28%, Q2 2%). Fig. 3(c) Q3 curves (fig3.json "c_q3"): 86-96% at 100K, 87-99% at 300K.

Comparison deck: `scripts/make_deck.py` (python-pptx; paper crops in results/report/paper_figs/) ->
results/report/residual_rl_Q2_Q3_vs_paper.pptx.

## Fig. 3 sim stand-in (paper: real robot; 2026-12-29)

(c) = learning curves of the Fig. 4(c) runs (no new training): all mu reach 88-93% by 100K and 94-98% by 300K.
(a)(b): new runs with `--set 'env.rot_choices=[0.0, 0.3490659, -0.3490659]'`, 10 seeds x 300K, Q2 (`results/logs/fig3.sh`,
tag `_fig3`) and Q3 (`results/logs/fig3q3.sh`, tag `_fig3q3`). Feasibility check (no training): `scripts/check_fig3.py`.
Evaluation: `scripts/eval_fig3.py [--tag _fig3q3]` (9 yaw combinations x 10 seeds x 50 episodes, checkpoints 200/250/300K)
-> results/fig3/eval*.csv; `scripts/export_fig3_json.py` -> results/fig3/fig3.json.

Paper format (300K; "No" = both straight, "Yes" = any of the 8 tilted combinations; the paper has 1 policy, 20 trials each):

| | No | Yes |
|---|---|---|
| paper residual (real robot, 8K steps) | 20/20 | 15/20 |
| paper pi_H | 20/20 | 2/20 |
| Q2 best policy (seed 6) / 10-seed mean | 100% / 47% | 88% / 25% |
| Q3 best policy (seed 6) / 10-seed mean | 100% / 46% | 91% / 30% |
| our pi_H (goal error e) | 34% | 0.8% |

Large seed spread: 3 (Q2) / 3-4 (Q3) seeds learn to stop above the blocks (0%). The success bonus (Q3) does not fix it.
Still improving at 300K (Q2 Yes: 8 / 18 / 25% at 200 / 250 / 300K). Video: results/videos/fig3_Q2_s6_push.mp4
(`scripts/play.py ... --yaw "20,0;0,-20;-20,20;20,20" --top`): the policy slides the held block along the tilted
block and wedges the standing blocks apart (they stay tilted, displacement < 15 mm); it does not rotate them straight.

Not done: Fig. 5 (sim-to-real), longer Fig. 3 training, more exploration for the stuck seeds.
