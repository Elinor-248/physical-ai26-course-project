import csv,json,sys,statistics,zipfile,hashlib,os
from pathlib import Path
from summarize_d2 import COLORS,write_csv
from replay_support import checkpoint_bundle_sha256
out=Path('outputs/D2_full')
H=(100,50,25,10)
def check():
    ck=Path(os.environ['CKPT'])
    cfg=json.loads((ck/'config.json').read_text())
    if cfg.get('chunk_size')!=100 or cfg.get('n_action_steps')!=100 or cfg.get('temporal_ensemble_coeff') is not None:
        sys.exit('Unexpected ACT configuration. Check config.json')
    def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    files={p.name:digest(p) for p in Path('D_analysis/scripts/D2_full').iterdir() if p.suffix in ('.py','.sh','.json')}
    files['checkpoint']=checkpoint_bundle_sha256(ck)
    files['eval']=digest(Path('eval/toy_blocks_collection_eval.py'))
    if files['eval']!=json.loads(Path('D_analysis/scripts/D2_full/D2_scene_manifest.json').read_text())['eval_sha256']:
        sys.exit('Official evaluation version mismatch')
    lock=out/'inputs.json'
    if lock.exists() and json.loads(lock.read_text())!=files:
        sys.exit('Inputs changed. Archive outputs/D2_full before starting a new comparison.')
    lock.write_text(json.dumps(files,indent=2))
def rate(k,n):
    return f'{k}/{n} ({100*k/n:.1f}%)' if n else '—'
def median(xs):
    return f'{statistics.median(xs):.2f}' if xs else '—'
def report(paths):
    assert len(paths)==4
    stats=[]; color=[]; paired={}; detail=[]
    for h,d in zip(H,paths):
        with (d/'rollout.jsonl').open() as f:meta=json.loads(next(f))
        if (int(meta['policy_action_horizon']),meta['replay_subset'],meta['num_envs'],meta['seed'])!=(h,'full',4,42):
            raise ValueError('Wrong run')
        with (d/'episode_metrics.csv').open() as f: rows=list(csv.DictReader(f))
        if len(rows)!=20 or len({r['scene_id'] for r in rows})!=20:raise ValueError('Expected 20 scenes')
        for r in rows:
            paired.setdefault(r['scene_id'],{'scene':r['scene_id']})['h'+str(h)]=int(r['success'])
            detail.append(dict(horizon=h,**r))
        def total(k):return sum(int(r[k]) for r in rows)
        n=total('success')
        if h==100: base=n
        win=sum(r['h100']==0 and r['h'+str(h)]==1 for r in paired.values())
        loss=sum(r['h100']==1 and r['h'+str(h)]==0 for r in paired.values())
        t=median([float(r['duration_last_sample_s']) for r in rows if int(r['success'])])
        stats.append(f"| {h} | {rate(n,20)} | {(n-base)*5:+d} | {win} | {loss} | {total('empty_close_events')} | {sum(int(r['empty_close_events'])>=2 for r in rows)} | {t} |")
        for c,name in zip(COLORS,'綠藍紅'):
            def num(k):return total(c+'_'+k)
            xy=median([float(r[c+'_first_xy_cm']) for r in rows if r[c+'_first_xy_cm']])
            color.append(f"| {h} | {name} | {rate(num('first_lift_ok'),num('attempted'))} | {rate(num('recovered'),num('first_attempt_failed'))} | {xy} | {num('empty_count')} | {num('lift_ge5cm')} | {num('in_box')} |")
    write_csv(out/'paired.csv',list(paired.values()))
    write_csv(out/'episodes.csv',detail)
    text="""# D2 ｜ ACT 推論頻率與積木抓取

V2 68K，固定 20 個 E3 歷史場景，4 個平行環境，seed 42。共 80 回合，配對單位為 20 個場景。此為歷史場景重播，不能當成新場景的官方分數。

## 完整任務與空夾

| 每次執行步數 | 任務成功 | 較 100 步差異（百分點） | 敗轉勝 | 勝轉敗 | 空夾次數 | 至少兩次空夾的回合 | 成功回合時間中位數（秒） |
|---:|---:|---:|---:|---:|---:|---:|---:|
"""+'\n'.join(stats)+"""

## 各色抓取診斷

| 步數 | 顏色 | 首次抬升／有嘗試 | 後續抬升／首次失敗 | 首次閉合 XY 中位數（cm） | 空夾次數 | 抬升回合／20 | 入盒回合／20 |
|---:|---|---:|---:|---:|---:|---:|---:|
"""+'\n'.join(color)+"""

持續閉合至少 0.5 秒才算一次嘗試，依閉合開始時 XY 最近的積木推估目標。閉合 0.5 秒後指距小於 5 mm 視為疑似空夾。XY 為夾爪與物件原點的水平距離，僅適合同色比較。兩次空夾可指向不同積木。破折號表示無可用樣本。

首次與恢復以該次閉合期間抬升至少 5 cm 判定。全程抬升以第 0.5 秒高度為基準。入盒依最後取樣的位置估計，完整成功時三色均計入。時間取終止前最後一筆模擬時間。完整成功依評估程式判定。

先比較完整成功及逐場得失，再看綠色首次抬升、空夾和恢復。若首次失敗樣本變少，恢復率也會受分母改變影響。每一回合相當於 5 個百分點。
"""
    (out/'report.md').write_text(text)
    print(text)
    with zipfile.ZipFile(out.parent/'D2_full_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in list(out.glob('*.csv'))+[out/'report.md',out/'inputs.json',Path('D_analysis/scripts/D2_full/D2_scene_manifest.json')]:
            z.write(p,p.name)
        for h,d in zip(H,paths):
            for name in ['episode_metrics.csv','rollout.jsonl','scene_readback.jsonl','trajectory.csv']:
                z.write(d/name,f'h{h}/{name}')
if __name__=='__main__':
    if sys.argv[1:]==['check']:check()
    else:report([Path(p) for p in sys.argv[1:]])
