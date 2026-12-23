"""Validate actual scene factors and outputs; derive paired per-scene diagnostics.
Standard library only. Works in simulator shell or on copied results.
"""
import argparse,csv,json,hashlib,math,statistics
from collections import defaultdict,Counter
from pathlib import Path
from replay_support import ReplayController,OBJECTS
COLORS=("green","blue","red")
BOX_RANGES=((-0.1425,0.1332),(-0.0959,0.0932),(0.0,0.11))
def read_jsonl(path):return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
def in_box(p,box):
    w,x,y,z=box["rot"];n=math.sqrt(w*w+x*x+y*y+z*z);w,x,y,z=w/n,-x/n,-y/n,-z/n
    a,b,c=[p[i]-box["pos"][i] for i in range(3)]
    tx,ty,tz=2*(y*c-z*b),2*(z*a-x*c),2*(x*b-y*a)
    q=(a+w*tx+y*tz-z*ty,b+w*ty+z*tx-x*tz,c+w*tz+x*ty-y*tx)
    return all(lo<v<hi for v,(lo,hi) in zip(q,BOX_RANGES))
def per_episode(rows,status,box):
    rows.sort(key=lambda r:int(r["step"]))
    if sum(r["is_last"]=="1" for r in rows)!=1 or rows[-1]["is_last"]!="1":
        raise ValueError("Missing/duplicate ending frame")
    if any(r["outcome"]!=status for r in rows):raise ValueError("Trace outcome mismatch")
    t=[float(r["time_s"]) for r in rows]
    if not t or any(b<=a for a,b in zip(t,t[1:])):raise ValueError("Non-increasing times")
    settled=next((k for k,v in enumerate(t) if v>=.5),None)
    if settled is None:raise ValueError("No post-settling state")
    out={"duration_last_sample_s":round(t[-1],4)}
    for c in COLORS:
        zs=[float(r[c+"_z"]) for r in rows]
        out[c+"_lift_ge5cm"]=int(max(zs[settled:])-zs[settled]>=.05)
        out[c+"_in_box"]=int(status=="succeeded" or in_box([float(rows[-1][c+"_"+a]) for a in "xyz"],box))
    events=[]; start=None
    for i,r in enumerate(rows+[{ "gripper_command":"0"}]):
        closed=float(r["gripper_command"])<0
        if closed and start is None:start=i
        if not closed and start is not None:
            if t[i-1]-t[start]>=.5:
                target=min(COLORS,key=lambda c:float(rows[start][c+"_xy_distance_m"]))
                lift=max(float(row[target+"_z"]) for row in rows[start:i])-float(rows[start][target+"_z"])
                width_index=next((k for k in range(start,i) if t[k]>=t[start]+.5),i-1)
                empty=float(rows[width_index]["gripper_width_m"])<.005
                events.append((target,lift>=.05,empty,100*float(rows[start][target+"_xy_distance_m"])))
            start=None
    out["sustained_close_attempts"]=len(events)
    out["empty_close_events"]=sum(e[2] for e in events)
    for c in COLORS:
        ce=[e for e in events if e[0]==c]
        out[c+"_first_xy_cm"]=round(ce[0][3],4) if ce else ""
        out[c+"_empty_count"]=sum(e[2] for e in ce)
        out[c+"_attempts"]=len(ce)
        out[c+"_first_lift_ok"]=int(bool(ce and ce[0][1]))
        out[c+"_attempted"]=int(bool(ce))
        out[c+"_first_attempt_failed"]=int(bool(ce and not ce[0][1]))
        out[c+"_recovered"]=int(bool(ce and not ce[0][1] and any(e[1] for e in ce[1:])))
    return out

def validate_and_summarize(path,manifest_path):
    path=Path(path)
    lines=read_jsonl(path/"rollout.jsonl")
    h=lines[0]; logs=lines[1:]
    if h.get("type")!="header":raise ValueError("No rollout header")
    controller=ReplayController(manifest_path,h["replay_subset"],h["num_envs"])
    if h["replay_manifest_sha256"]!=hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest():
        raise ValueError("Different manifest used in live run")
    if h["replay_scene_ids"]!=controller.scene_ids or len(logs)!=len(controller.scenes):
        raise ValueError("Wrong or incomplete scenario set")
    if h["eval_sha256"]!=controller.manifest["eval_sha256"] or h["episode_length_s"]!=60:
        raise ValueError("Official evaluation changed")
    readback=read_jsonl(path/"scene_readback.jsonl")
    if [x["scene_id"] for x in readback]!=controller.scene_ids:
        raise ValueError("Incomplete/different readback")
    result=[]
    by_episode=defaultdict(list)
    with (path/"trajectory.csv").open(newline="") as f:
        for row in csv.DictReader(f):by_episode[int(row["episode"])].append(row)
    if set(by_episode)!=set(range(len(logs))):raise ValueError("Unexpected or missing trace episode IDs")
    for offset in range(0,len(logs),controller.num_envs):
        controller.set_batch(offset)
        sub=logs[offset:offset+controller.num_envs]
        controller.verify([x["factors"] for x in sub],[x.get("instruction") for x in sub])
        rb=readback[offset:offset+controller.num_envs]
        controller.verify([x["actual_factors"] for x in rb],[x.get("instruction") for x in rb])
        for i,r in enumerate(sub):
            n=offset+i
            if r.get("type")!="episode" or r["episode"]!=n or r["status"] not in ("succeeded","failed"):
                raise ValueError("Aborted, wrong or incomplete replay episode")
            scene=controller.scene_for_env(i)
            extras=per_episode(by_episode[n],r["status"],h["fixed_objects"]["storage_box"])
            result.append({"scene_id":scene["scene_id"],"source_episode":scene["source_episode"],"success":int(r["status"]=="succeeded"),**extras})
    return h,result

def write_csv(path, rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",type=Path,default=Path("D_analysis/scripts/D2_full/D2_scene_manifest.json"))
    p.add_argument("run_dirs",nargs="+",type=Path)
    p.add_argument("--comparison-out",type=Path)
    a=p.parse_args()
    runs={}
    ref=None
    for d in a.run_dirs:
        h,rows=validate_and_summarize(d,a.manifest)
        settings=tuple(h[k] for k in ("eval_sha256","replay_manifest_sha256","replay_subset","checkpoint_model_sha256","checkpoint_bundle_sha256","num_envs","seed","episode_length_s"))
        if ref is None:ref=settings
        if settings!=ref:raise ValueError("Runs differ in fixed experimental conditions")
        horizon=int(h["policy_action_horizon"])
        if horizon in runs:raise ValueError("Duplicate horizon. Provide precisely one directory per tested horizon")
        runs[horizon]=rows
        write_csv(d/"episode_metrics.csv",rows)
        print(f"h={horizon}: success {sum(r['success'] for r in rows)}/{len(rows)}; all scenes verified")
    if len(runs)==1:return
    if 100 not in runs:raise ValueError("Paired comparison requires horizon 100 baseline")
    baseline={r["scene_id"]:r for r in runs[100]}
    comp=[]
    for horizon,rows in sorted(runs.items(),reverse=True):
        n=len(rows)
        if set(r["scene_id"] for r in rows)!=set(baseline):raise ValueError("Scenario mismatch")
        change=[r["success"]-baseline[r["scene_id"]]["success"] for r in rows]
        rec={"horizon":horizon,"episodes":n,"success_n":sum(r["success"] for r in rows),
             "fail_to_pass":change.count(1),"pass_to_fail":change.count(-1),
             "empty_closes":sum(r["empty_close_events"] for r in rows),
             "mean_duration_last_sample_s":round(statistics.mean(r["duration_last_sample_s"] for r in rows),3)}
        for c in COLORS:
            for key in ("lift_ge5cm","in_box","first_lift_ok","attempted","first_attempt_failed","recovered"):
                rec[c+"_"+key+"_n"]=sum(r[c+"_"+key] for r in rows)
        comp.append(rec);print(rec)
    if a.comparison_out:write_csv(a.comparison_out,comp)
if __name__=="__main__":main()
