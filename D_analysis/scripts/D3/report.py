import csv,json,sys,statistics,zipfile,hashlib,os
from pathlib import Path
from summarize import COLORS,write_csv
from replay_support import checkpoint_bundle_sha256
out=Path('outputs/D3')
H=(100,50)
def rate(k,n):
    return f'{k}/{n} ({100*k/n:.1f}%)' if n else '—'
def median(xs):
    return f'{statistics.median(xs):.2f}' if xs else '—'
def report(paths):
    assert len(paths)==2
    stats=[]; color=[]; paired={}; detail=[]
    for h,d in zip(H,paths):
        with (d/'rollout.jsonl').open() as f:meta=json.loads(next(f))
        if (int(meta['policy_action_horizon']),meta['replay_subset'],meta['num_envs'],meta['seed'])!=(h,'full',4,2026):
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
    text="""# D3 ｜ ACT 新場景配對驗證

V2 68K，seed 2026。先用官方任務重置抽取 20 個新場景，再以 4 個平行環境重播兩組，共 40 回合。此為同分布配對驗證，不等同獨立官方排行榜分數。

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
    from math import comb
    discordant=win+loss
    p=min(1.0,2*sum(comb(discordant,i) for i in range(min(win,loss)+1))/2**discordant)
    text+=f"\n## 配對比較\n\n50 步對 100 步，淨增 {win-loss:+d} 回合，差異 {(win-loss)*5:+d} 個百分點。雙尾精確 McNemar p = {p:.5f}。推論假設場景之間獨立，20 對樣本有限。單一種子無法證明對其他分布或實機也有相同效果。\n"
    (out/'report.md').write_text(text)
    print(text)
    with zipfile.ZipFile(out/'results.tmp','w',zipfile.ZIP_DEFLATED) as z:
        for p in list(out.glob('*.csv'))+[out/'report.md',out/'inputs.json',out/'scenes.json']:
            z.write(p,p.name)
        for h,d in zip(H,paths):
            for name in ['episode_metrics.csv','rollout.jsonl','scene_readback.jsonl','trajectory.csv']:
                z.write(d/name,f'h{h}/{name}')
    with zipfile.ZipFile(out/'results.tmp') as z:
        if z.testzip() is not None:raise RuntimeError('Bad archive')
    (out/'results.tmp').replace(out.parent/'D3_results.zip')
if __name__=='__main__':
    report([Path(p) for p in sys.argv[1:]])
