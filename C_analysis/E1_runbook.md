# E1 操作手冊（GlowsAI）

目標：用 V1 的 ACT 20K checkpoint 跑兩組 rollout，各 20 回合。
- E1-a 分布內：`C_analysis/eval/toy_blocks_collection_eval_indist.py`（位置與光照 = V1 訓練範圍）
- E1-b 官方：`eval/toy_blocks_collection_eval.py`

GlowsAI 按小時計費，所以「開機前」的事全部在 Mac 上做完再開機。

## A. 開機前（在 Mac，不花點數）

1. 上傳 checkpoint 到 Hugging Face（先跟 B 打招呼，並確認對 PhysicalTIIPM 有寫入權限）
   ```bash
   cd ~/physical-ai26-course-project && source .venv/bin/activate
   hf auth login          # 貼上有 write 權限的 token
   hf upload PhysicalTIIPM/toyblocks_act_v1_20k \
     ~/physicalai26-hw/B_experiment_results/models/ACT_20K --repo-type model
   ```
2. 把 C_analysis 推到組內 fork（雲端要 git pull 才拿得到 eval 檔與腳本）
   ```bash
   git add C_analysis/
   git commit -m "Add C-stage analysis scripts and E1 in-distribution eval"
   git push origin main
   ```
   `C_analysis/outputs/` 已被 `C_analysis/.gitignore` 排除，圖檔不會推上去。

## B. 開機後（雲端，透過 SSH）

以下指令全部在 GlowsAI 實例上執行（SSH 連進去之後），不是在 Mac。實例是一台全新的電腦，裡面沒有你 Mac 上的任何檔案，所以要重新 clone。

1. 開 RTX 4090 實例，用 GlowsAI 給的 ssh 指令連進去。
2. 取得 repo 與環境（依課程 GlowsAI 指南；以下為 PDF 4.3–4.4 的流程）
   ```bash
   git clone https://github.com/Elinor-248/physical-ai26-course-project
   cd physical-ai26-course-project
   make install-sim        # 約 20 GB，第一次最久
   make launch-sim         # 進入 (simulator) shell
   ```
   若 host 安裝失敗，改用 container：`make launch-isaaclab-glowsai-4090`。
3. 下載 checkpoint
   ```bash
   hf auth login
   hf download PhysicalTIIPM/toyblocks_act_v1_20k --repo-type model \
     --local-dir checkpoints/toyblocks_act_v1_20k
   ```
4. 先跑 smoke test（4 回合），確認不報錯、有產生 log 與 CSV
   ```bash
   bash C_analysis/run_e1.sh smoke
   ```
   第一次啟動 Isaac Sim 要編譯 shader，會多等幾分鐘。
5. 正式跑
   ```bash
   bash C_analysis/run_e1.sh indist
   bash C_analysis/run_e1.sh official
   ```
   預設 4 個環境並行、20 回合、seed 42。每個回合都有逐步軌跡（座標已扣除環境原點，與 rollout log 同座標系）；
   回合結束後不再記錄，CSV 另有 `env_id`、`outcome`、`is_last` 欄位。
   smoke test 後先在雲端檢查（比只看 `head -2` 完整）：
   ```bash
   python -c "
   import csv,glob
   f=sorted(glob.glob('outputs/diagnostics/E1smoke_*.csv'))[-1]
   r=list(csv.DictReader(open(f)))
   print(f, len(r), 'rows')
   print('episodes:', sorted({x['episode'] for x in r}), 'outcomes:', sorted({(x['episode'],x['outcome']) for x in r}))
   print('green_x range:', round(min(float(x['green_x']) for x in r),3), round(max(float(x['green_x']) for x in r),3))
   print('is_last rows:', sum(x['is_last']=='1' for x in r))
   "
   ```
   通過條件：4 個回合、green_x 在 3.1–3.6 之間、is_last 剛好 4 筆、成功回合的列數比其他回合少。
   若並行出錯，改用 `NUM_ENVS=1 bash C_analysis/run_e1.sh indist`（慢約 3 倍以上）。

## C. 收尾（關機前一定要做）

1. 在 Mac 的新終端機把結果抓回來（ssh 參數照 GlowsAI 給的填）
   ```bash
   mkdir -p ~/physicalai26-hw/E1_results
   scp -P <port> "root@<host>:~/physical-ai26-course-project/outputs/logs/E1*" ~/physicalai26-hw/E1_results/
   scp -P <port> "root@<host>:~/physical-ai26-course-project/outputs/diagnostics/E1*" ~/physicalai26-hw/E1_results/
   scp -P <port> "root@<host>:~/physical-ai26-course-project/outputs/rollout/*.jsonl" ~/physicalai26-hw/E1_results/
   ```
2. 確認檔案都在 Mac 上之後，再停止或刪除實例。刪除後雲端檔案無法復原。
3. 若同一次開機要接著讓 A 收 V2，就不要關機，直接交接。

## D. 回到 Mac 後分析

```bash
cd ~/physical-ai26-course-project && source .venv/bin/activate
R=~/physicalai26-hw/E1_results
python C_analysis/e1_summary.py \
  --run E1-a $R/<E1a 的 jsonl> $R/E1a_indist_<時間>.csv \
  --run E1-b $R/<E1b 的 jsonl> $R/E1b_official_<時間>.csv
python C_analysis/e0c_trajectory_overlay.py --rollout-csv $R/E1a_indist_<時間>.csv --label E1-a \
  --out C_analysis/outputs/e1a_trajectory.png
python C_analysis/e0b_gripper_width.py --dataset datasets/PhysicalTIIPM/toyblocks_sm_v1 \
  --rollout-csv $R/E1a_indist_<時間>.csv --out C_analysis/outputs/e1a_gripper_width.png
```
jsonl 與 CSV 的對應：看 jsonl 第一行的 `eval_file`（indist 或官方）與檔案時間。

## 時間估計

B 的紀錄：單環境 3 回合含啟動約 12 分鐘，每回合約 3.5–4 分鐘。
- 單環境：40 回合約 2.5 小時
- 4 環境並行：smoke test（1 輪 4 回合，含首次 shader 編譯與載入）約 14 分鐘；正式 20 回合預估每組 40–60 分鐘
- 另加首次安裝與 shader 編譯，時間依網速而定
