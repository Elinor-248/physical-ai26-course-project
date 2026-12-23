"""Run from course project root using simulator Python."""
import hashlib, json, fcntl, shutil, sys, subprocess, tempfile, time
from pathlib import Path
from replay_support import check_eval_source, checkpoint_bundle_sha256
from sampling import validate
from summarize import validate_and_summarize, write_csv
from report import report
src=Path(__file__).resolve().parent
out=Path("outputs/D3")
task=Path("eval/toy_blocks_collection_eval.py")
ck=Path("checkpoints/toyblocks_act_v2_68k")
old=src/"D2_scene_manifest.json"
manifest=out/"scenes.json"
def digest(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()
def commit(p,text):
    tmp=p.with_suffix('.part')
    tmp.write_text(text)
    tmp.replace(p)
def launch(h):
    name=('sample' if not h else f'h{h}')+'_'+str(time.time_ns())
    d=out/name
    print('D3 | '+('sample 20 new scenes' if not h else f'h={h} | 20 episodes'),flush=True)
    with tempfile.TemporaryDirectory() as tmp, (out/(name+'.log')).open('w') as log:
        base=ck
        if h:
            base=Path(tmp)/'model'
            shutil.copytree(ck,base)
        args=[sys.executable,'-u',str(src/'rollout_replay.py'),f'--task={task}',
              '--policy_type=lerobot-act',f'--policy_checkpoint_path={base}',f'--checkpoint_origin={ck}',
              f'--policy_action_horizon={h or 100}','--device=cuda','--enable_cameras','--headless',
              '--num_envs=4','--eval_rounds=20','--seed=2026',f'--replay_manifest={manifest if h else old}',
              '--replay_subset=full',f'--replay_run_dir={d}']
        if not h:args.append('--sample_only')
        with subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace') as proc:
            for line in proc.stdout:
                print(line,end='',flush=True)
                log.write(line);log.flush()
            if proc.wait():raise SystemExit('Failed. Inspect '+log.name)
    return d
def main():
    if not task.is_file() or not (ck/'model.safetensors').is_file():
        sys.exit('Check project root, official eval and checkpoints/toyblocks_act_v2_68k')
    out.mkdir(parents=True,exist_ok=True)
    guard=(out/'lock').open('a')
    try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:sys.exit('D3 is already running')
    prior=json.loads(old.read_text())
    check_eval_source(task,prior)
    cfg=json.loads((ck/'config.json').read_text())
    if (cfg.get('chunk_size'),cfg.get('n_action_steps'),cfg.get('temporal_ensemble_coeff'))!=(100,100,None):
        sys.exit('Expected D2 ACT checkpoint configuration')
    bundle=checkpoint_bundle_sha256(ck)
    d2=Path('outputs/D2_full/inputs.json')
    if d2.exists() and json.loads(d2.read_text())['checkpoint']!=bundle:
        sys.exit('Checkpoint differs from D2')
    ident=dict(seed=2026,horizons=[100,50],num_envs=4,episodes=20,checkpoint=bundle,
               model=digest(ck/'model.safetensors'),eval=digest(task),
               code={p.name:digest(p) for p in src.glob('*.py')},historical_manifest=digest(old))
    lock=out/'inputs.json'
    if not manifest.exists():
        if lock.exists():sys.exit('Missing locked D3 scenes. Restore before resuming.')
        sample=launch(None)
        validate(sample/'scenes.json',prior)
        commit(manifest,(sample/'scenes.json').read_text())
    validate(manifest,prior)
    ident['manifest']=digest(manifest)
    if lock.exists() and json.loads(lock.read_text())!=ident:
        sys.exit('Inputs changed. Do not mix runs.')
    commit(lock,json.dumps(ident,indent=2))
    dirs=[]
    for h in (100,50):
        marker=out/f'h{h}.done'
        d=Path(marker.read_text().strip()) if marker.exists() else launch(h)
        header,rows=validate_and_summarize(d,manifest)
        for key,expected in [('seed',2026),('num_envs',4),('policy_action_horizon',h),('replay_subset','full'),
                             ('checkpoint_model_sha256',ident['model']),('checkpoint_bundle_sha256',bundle)]:
            if header[key]!=expected:raise ValueError('Mismatch: '+key)
        write_csv(d/'episode_metrics.csv',rows)
        print(f"h={h}: success {sum(r['success'] for r in rows)}/20; all scenes verified",flush=True)
        commit(marker,str(d))
        dirs.append(d)
    subprocess.run([sys.executable,str(src/'summarize.py'),'--manifest',str(manifest),*map(str,dirs),
                    '--comparison-out',str(out/'comparison.csv')],check=True)
    report(dirs)
    print('D3 COMPLETE: outputs/D3_results.zip')
if __name__=='__main__':main()
