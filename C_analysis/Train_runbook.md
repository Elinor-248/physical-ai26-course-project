# V2 訓練與 E3 評估操作手冊（GlowsAI，分兩天）

- **Day 1（約 3.5–4 小時）**：下載 V1、V2，合併成 `toyblocks_sm_v2_combined`，訓練 ACT 68K 步，把 20K 和 68K 的 checkpoint 上傳到 HF。
- **Day 2（約 2 小時）**：從 HF 下載 checkpoint，評估 68K（indist＋official）和 20K（official）。

訓練設定照 B 的 V1 模型（`B_experiment_results/models/ACT_20K/train_config.json`），只改三項：
- 資料集：V1 → V1+V2 合併（83 筆）
- 步數：20,000 → 68,000
- 存檔間隔：5,000 → 20,000

其餘不變：ACT 預設值（chunk 100、ResNet-18、lr 1e-5）、batch 8、seed 1000、不開影像增強。

20K checkpoint 和 V1 模型步數相同，所以它的 official 結果就是「只換資料」的對照組。

## A. 開機前（在 Mac，不花點數）

1. 把腳本推到組內 fork（A 已經推了新的 commit，所以先 pull）
   ```bash
   cd ~/physical-ai26-course-project && source .venv/bin/activate
   rm -f .git/stale-maintenance-lock-claude
   git pull --no-edit origin main
   git add C_analysis/
   git status            # 應該只有 merge_v2.py、run_train.sh、Train_runbook.md、run_e1.sh
   git commit -m "Add V2 merge/training scripts and runbook; LABEL option in run_e1.sh"
   git push origin main
   ```
2. 準備一個有 **write** 權限的 HF token（Settings → Access Tokens）。用完記得刪除。

## B. Day 1：合併與訓練（在 GlowsAI，透過 SSH）

以下都在 GlowsAI 實例上執行，不是在 Mac。

### B1. 開機與環境（約 20–30 分）

1. 開 RTX 4090 實例，用 GlowsAI 給的 ssh 指令連進去。
2. **先開 tmux**，之後斷線也不會中斷：
   ```bash
   tmux new -s train
   ```
   斷線後重新 SSH 進來，用 `tmux attach -t train` 回到原畫面。
3. 關掉 conda、確認有 uv 和 ffmpeg：
   ```bash
   conda deactivate 2>/dev/null; conda deactivate 2>/dev/null
   command -v uv || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
   command -v ffmpeg || { sudo apt-get update && sudo apt-get install -y ffmpeg; }
   ```
   如果提示說沒有 sudo，把 `sudo ` 拿掉再執行一次。
4. 取得 repo、安裝一般環境（訓練用這個，**不用** install-sim）：
   ```bash
   git clone https://github.com/Elinor-248/physical-ai26-course-project
   cd physical-ai26-course-project
   make install-gen
   source .venv/bin/activate
   ```
   提示字元前面出現 `(physical-ai26-course-project)` 或 `(.venv)` 就是成功。
5. 登入 HF：
   ```bash
   hf auth login
   ```
   貼上 write token。問 `Add token as git credential?` 時回答 `n`。

### B2. 下載與合併（約 20–30 分）

1. 下載完整的 V1、V2（這次要含 `videos/`，所以不加 `--include`）：
   ```bash
   hf download PhysicalTIIPM/toyblocks_sm_v1 --repo-type dataset --revision 336d34d5736ba0957a2ae7a99e8e23a12f9c65d4 --local-dir datasets/PhysicalTIIPM/toyblocks_sm_v1
   hf download PhysicalTIIPM/toyblocks_sm_v2 --repo-type dataset --revision 1ff873f42520f44abb0a893fa2b265db745a5dfd --local-dir datasets/PhysicalTIIPM/toyblocks_sm_v2
   ```
2. 合併並上傳：
   ```bash
   python C_analysis/merge_v2.py --push
   ```
   預期看到：
   ```
   input  toyblocks_sm_v1: 25 episodes, 60625 frames
   input  toyblocks_sm_v2: 58 episodes, 143396 frames
   output toyblocks_sm_v2_combined: 83 episodes, 204021 frames -> ...
   CHECK ... PASS
   pushed PhysicalTIIPM/toyblocks_sm_v2_combined  revision <一串 40 字元>   <- write this down
   ```
   **把 revision 記下來**，報告和 data_log 都要用。
   - 出現 `FAIL` 或錯誤訊息：先不要訓練，把畫面貼給 Claude。
   - 合併成功但上傳失敗：通常是 token 權限不足，換 token 後執行 `python C_analysis/merge_v2.py --overwrite --push`。

### B3. 訓練（約 3 小時）

1. 開始訓練：
   ```bash
   bash C_analysis/run_train.sh train
   ```
   開頭會印出 GPU 名稱和設定。log 裡要看到 `dataset.num_episodes=83`。
2. **約 10 分鐘後確認速度**：在 Mac 開一個**新的終端機分頁**，用同一個 ssh 指令再連一次（不用進 tmux），然後執行：
   ```bash
   cd ~/physical-ai26-course-project && source .venv/bin/activate
   bash C_analysis/run_train.sh status
   ```
   每一行 `step:` 裡有 `updt_s`（每步運算秒數）和 `data_s`（每步讀資料秒數）。
   剩餘時間 ≈ (68000 − 目前步數) × (updt_s + data_s) 秒。
   - 約 0.15 秒／步 → 68K 約 2.8 小時，照原計畫。
   - 明顯更慢、今天會跑不完 → 見 B5 的退路。
   - `data_s` 比 `updt_s` 大很多，表示卡在讀影片，把數字貼給 Claude。
3. **20K checkpoint 一出現就先上傳**（約開訓 50 分鐘後；用第二個分頁，訓練不用停）：
   ```bash
   bash C_analysis/run_train.sh status      # checkpoints: 裡出現 020000
   bash C_analysis/run_train.sh upload 020000 toyblocks_act_v2_20k
   ```
   這份就是對照組，先存到 HF 最保險。
4. 中途可以離開。回來後用 `status` 看進度，或 `tmux attach -t train` 看原畫面。

### B4. 收尾（關機前一定要做）

1. 訓練結束時，畫面最後會列出 `020000 040000 060000 068000 last`。上傳 68K：
   ```bash
   bash C_analysis/run_train.sh upload 068000 toyblocks_act_v2_68k
   ```
2. 到 HF 網頁確認兩個 model repo 都有 `config.json` 和 `model.safetensors`：
   - `PhysicalTIIPM/toyblocks_act_v2_20k`
   - `PhysicalTIIPM/toyblocks_act_v2_68k`
3. 在 **Mac 的新終端機**把訓練 log 抓回來（`-P` 後面接 GlowsAI 給的 port）：
   ```bash
   mkdir -p ~/physicalai26-hw/V2_train_results
   scp -P <port> "root@<host>:/home/glows/physical-ai26-course-project/outputs/logs/train_*" ~/physicalai26-hw/V2_train_results/
   ```
   路徑如果不對，先在雲端執行 `pwd` 看 repo 的實際位置再替換。
4. 雲端登出 HF：`hf auth logout`
5. 確認 Mac 上有 log、HF 上有兩個模型，再停止或刪除實例。

### B5. 今天跑不完的退路

訓練每 2 萬步存一次。必須離開時：
1. `bash C_analysis/run_train.sh status` 看最新的 checkpoint（例如 `040000`）。
2. 上傳它：`bash C_analysis/run_train.sh upload 040000 toyblocks_act_v2_40k`
3. 照 B4 收尾。Day 2 改用這份評估，報告寫明實際步數。

20K 已經在 B3 先上傳，所以對照組一定保得住。

## C. Day 2：評估（約 2 小時）

1. 開機、開 tmux、關 conda（同 B1 的 1–3）。
2. 安裝模擬器環境（同 E1）：
   ```bash
   git clone https://github.com/Elinor-248/physical-ai26-course-project
   cd physical-ai26-course-project
   make install-sim
   make launch-sim
   ```
3. 登入 HF（read 權限就夠），下載兩個 checkpoint：
   ```bash
   hf auth login
   hf download PhysicalTIIPM/toyblocks_act_v2_68k --repo-type model --local-dir checkpoints/toyblocks_act_v2_68k
   hf download PhysicalTIIPM/toyblocks_act_v2_20k --repo-type model --local-dir checkpoints/toyblocks_act_v2_20k
   ```
4. 依序評估（每組約 30 分鐘；設定和 E1 相同：4 環境、20 回合、seed 42）：
   ```bash
   CKPT=checkpoints/toyblocks_act_v2_68k LABEL=E3_68k bash C_analysis/run_e1.sh indist
   CKPT=checkpoints/toyblocks_act_v2_68k LABEL=E3_68k bash C_analysis/run_e1.sh official
   CKPT=checkpoints/toyblocks_act_v2_20k LABEL=E3_20k bash C_analysis/run_e1.sh official
   ```
   第一次啟動 Isaac Sim 要編譯 shader，第一組會多等幾分鐘。
   進度看法同 E1：`wc -l outputs/rollout/*.jsonl`，行數會隨回合增加。
5. 在 **Mac 的新終端機**把結果抓回來：
   ```bash
   mkdir -p ~/physicalai26-hw/E3_results
   scp -P <port> "root@<host>:/home/glows/physical-ai26-course-project/outputs/logs/E3*" ~/physicalai26-hw/E3_results/
   scp -P <port> "root@<host>:/home/glows/physical-ai26-course-project/outputs/diagnostics/E3*" ~/physicalai26-hw/E3_results/
   scp -P <port> "root@<host>:/home/glows/physical-ai26-course-project/outputs/rollout/*.jsonl" ~/physicalai26-hw/E3_results/
   ```
6. `hf auth logout`，確認檔案都在 Mac 上之後再關機。

## D. 回到 Mac 後

```bash
cd ~/physical-ai26-course-project && source .venv/bin/activate
R=~/physicalai26-hw/E3_results
python C_analysis/e1_summary.py \
  --run E3-68k-indist $R/<jsonl> $R/E3_68k_indist_<時間>.csv \
  --run E3-68k-official $R/<jsonl> $R/E3_68k_official_<時間>.csv \
  --run E3-20k-official $R/<jsonl> $R/E3_20k_official_<時間>.csv
```
jsonl 與 CSV 的對應：看 jsonl 第一行的 `eval_file` 和檔案時間，三份 jsonl 依時間順序對應上面三組。

合併版 Gate 2（留紀錄用）：
```bash
hf download PhysicalTIIPM/toyblocks_sm_v2_combined --repo-type dataset --include "data/*" --include "meta/*" --local-dir datasets/PhysicalTIIPM/toyblocks_sm_v2_combined
python scripts/store.py ingest --dataset datasets/PhysicalTIIPM/toyblocks_sm_v2_combined --task HCIS-ToyBlocksCollection-SingleArm-v0
python scripts/store.py verify --store stores/toyblocks_sm_v2_combined --spec my_specs/object_pose_public_v1.ttl my_specs/lighting_eval_v1.ttl
```
