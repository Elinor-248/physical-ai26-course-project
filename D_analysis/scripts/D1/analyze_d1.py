#!/usr/bin/env python3
"""D1 offline analysis. No training and no changes to source inputs.
Usage: python analyze_d1.py /path/file-000.parquet --sources C_analysis/results/E3 --out results
Requires numpy, pandas, pyarrow, matplotlib. e0d_grasp_analysis.py from team repo
is used for forward kinematics and grasp segmentation.
"""
import argparse, json, sys, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap=argparse.ArgumentParser()
ap.add_argument("parquet",type=Path)
ap.add_argument("--sources",type=Path,default=Path("sources"))
ap.add_argument("--out",type=Path,default=Path("results"))
args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(args.sources.resolve().parents[1]))
from e0d_grasp_analysis import fk_gripper, close_segments, grasps
colors=("green","blue","red")
bounds={"green":(3.42,3.48,.79,.85),"blue":(3.30,3.36,.79,.85),"red":(3.36,3.42,.69,.75)}
train_bounds={"green":(3.20,3.30,.90,1.00),"blue":(3.35,3.45,.75,.85),"red":(3.45,3.55,.85,.95)}
l_bounds=(2500,8000,3000,6500)
def cellxy(x,y,b,grid):
    x0,x1,y0,y1=b
    if not (x0<=x<=x1 and y0<=y<=y1): return "outside"
    a=min(grid-1,int((x-x0)/(x1-x0)*grid)); b=min(grid-1,int((y-y0)/(y1-y0)*grid))
    return f"x{a}y{b}"
def annotate(d):
    for c in colors:
        d[c+"_cell"]=cellxy(d[c+"_x"],d[c+"_y"],bounds[c],2)
        d[c+"_original_region"]=cellxy(d[c+"_x"],d[c+"_y"],train_bounds[c],2)!="outside"
    d["light_cell"]=cellxy(d["light_intensity"],d["light_temperature"],l_bounds,3)
    d["all_public"]=all(d[c+"_cell"]!="outside" for c in colors)
    d["all_original"]=all(d[c+"_original_region"] for c in colors)
    d["position_tuple"]="|".join(d[c+"_cell"] for c in colors)
    d["joint_tuple"]=d["position_tuple"]+"|"+d["light_cell"]
    return d
p=pq.read_table(args.parquet)
ep=np.asarray(p["episode_index"]); fr=np.asarray(p["frame_index"]); timestamp=np.asarray(p["timestamp"],dtype=float)
action=np.array(p["action"].to_pylist(),dtype=float); state=np.array(p["observation.state"].to_pylist(),dtype=float)
blocks={c:np.array(p[f"object_position.{c}_block"].to_pylist(),dtype=float) for c in colors}
light=np.array(p["lighting.rect_light"].to_pylist(),dtype=float)
task=np.asarray(p["task_index"])
assert len(np.unique(ep))==83 and len(ep)==204021
# Use first frame of each episode. Sort every episode by frame_index.
demos=[]; grasprows=[]
for e in np.unique(ep):
    inds=np.flatnonzero(ep==e); inds=inds[np.argsort(fr[inds])]
    t=timestamp[inds]-timestamp[inds[0]]
    assert np.all(np.diff(t)>0)
    obj={c:blocks[c][inds] for c in colors}
    starts={c:obj[c][0] for c in colors}
    a=action[inds]; st=state[inds]
    grip=fk_gripper(st[:,:7])
    data={"t":t,"grip":grip,"width":st[:,7]+st[:,8],"cmd":a[:,7],**obj}
    gg=grasps(data)
    segs=close_segments(t,a[:,7])
    raw=np.count_nonzero(np.diff(np.r_[False,a[:,7]<0].astype(int))==1)
    d={"episode":int(e),"frames":len(inds),"duration_s":t[-1],"task_index":int(task[inds[0]]),
       "light_intensity":light[inds[0],0],"light_temperature":light[inds[0],1],
       "raw_close_count":int(raw),"sustained_close_count":len(gg),
       "grasp_order":"".join(g["target"][0].upper() for g in gg)}
    for c in colors:
        for j,axis in enumerate("xyz"): d[c+"_"+axis]=starts[c][j]
    annotate(d); demos.append(d)
    for g,(s,z) in zip(gg,segs):
        # Existing team's grasp segmentation uses nearest XY object, which is a heuristic.
        # Independently check that at least one block really moves up within the segment.
        peak={c:float((obj[c][s:z,2].max()-obj[c][s,2])*100) for c in colors}
        rec={"episode":int(e),"all_public":d["all_public"],"all_original":d["all_original"],
             "target_cell":d[g["target"]+"_cell"],"light_cell":d["light_cell"],
             **g,"max_any_lift_cm":max(peak.values()),"max_lift_color":max(peak,key=peak.get),
             "closed_duration_s":float(t[z-1]-t[s]),"task_index":d["task_index"]}
        grasprows.append(rec)
D=pd.DataFrame(demos); G=pd.DataFrame(grasprows)
D.to_csv(args.out/"demo_episode_features.csv",index=False)
G.to_csv(args.out/"demo_grasps.csv",index=False)

# Rollout logs only: per-episode outcomes, scene states, and instruction, no trajectory.
runs={"20K-official":"20261210-065916.jsonl","68K-official":"20261210-064033.jsonl","68K-original-range":"20261210-071555.jsonl"}
R=[]
for label,name in runs.items():
    for r in map(json.loads,(args.sources/name).read_text().strip().splitlines()):
        if r["type"]!="episode":continue
        f=r["factors"]; d={"run":label,"episode":r["episode"],"status":r["status"],"success":int(r["status"]=="succeeded"),
              "instruction":r["instruction"],"light_intensity":f["lighting"]["rect_light"][0],"light_temperature":f["lighting"]["rect_light"][1]}
        for c in colors:
            for j,axis in enumerate("xyz"):d[c+"_"+axis]=f["object_position"][c+"_block"][j]
        R.append(annotate(d))
R=pd.DataFrame(R)
# Scale by official grid cell sizes: 3 cm XY, 1833 intensity, 1167 K.
# Ignore z (rollout starts airborne, demonstrations already settled); no instruction in nearest metric.
pos=[c+"_"+a for c in colors for a in "xy"]; features=pos+["light_intensity","light_temperature"]
scale=np.array([.03]*6+[(8000-2500)/3,(6500-3000)/3])
A=D[features].to_numpy()/scale; X=R[features].to_numpy()/scale
distance=np.linalg.norm(X[:,None,:]-A[None,:,:],axis=2)
for col,ds in [("joint",distance),("position",np.linalg.norm(X[:,None,:6]-A[None,:,:6],axis=2)),
               ("lighting",np.linalg.norm(X[:,None,6:]-A[None,:,6:],axis=2))]:
    order=ds.argsort(axis=1)
    R[col+"_nearest_episode"]=D.episode.to_numpy()[order[:,0]]
    R[col+"_nearest_dist"]=np.take_along_axis(ds,order[:,:1],axis=1).ravel()
    R[col+"_3nn_mean_dist"]=np.take_along_axis(ds,order[:,:3],axis=1).mean(axis=1)
for c in colors:
    dist=np.linalg.norm(R[[c+"_x",c+"_y"]].to_numpy()[:,None,:]-D[[c+"_x",c+"_y"]].to_numpy()[None,:,:],axis=2)*100
    R[c+"_nearest_cm"]=dist.min(axis=1)
    R[c+"_cell_demo_count"]=[sum(D[c+"_cell"]==x) if x!="outside" else np.nan for x in R[c+"_cell"]]
R["light_cell_demo_count"]=[sum(D.light_cell==x) if x!="outside" else np.nan for x in R.light_cell]
R["position_combo_demo_count"]=[sum((D.position_tuple==x)&D.all_public) if ok else np.nan for x,ok in zip(R.position_tuple,R.all_public)]
R["joint_combo_demo_count"]=[sum((D.joint_tuple==x)&D.all_public) if ok else np.nan for x,ok in zip(R.joint_tuple,R.all_public)]
R.to_csv(args.out/"rollout_scene_metrics.csv",index=False)
# Count covered cells and compare evaluation outcomes on each area.
cells=[]
for c in colors+("light",):
    col=c+"_cell"
    for cell, n in D[col].value_counts().sort_index().items():
        for label in runs:
            ss=R[(R.run==label)&(R[col]==cell)]
            cells.append({"axis":c,"cell":cell,"training_episodes":int(n),"run":label,"eval_n":len(ss),"success_n":int(ss.success.sum()),
                          "success_rate":float(ss.success.mean()) if len(ss) else np.nan})
C=pd.DataFrame(cells);C.to_csv(args.out/"cell_counts.csv",index=False)
# Exact match by all logged scene features plus instruction (not episode ID alone).
cols=["green_x","green_y","green_z","blue_x","blue_y","blue_z","red_x","red_y","red_z","light_intensity","light_temperature","instruction"]
pairs=R[R.run=="20K-official"].merge(R[R.run=="68K-official"],on=cols,suffixes=("_20K","_68K"))
pairs[["episode_20K","episode_68K","success_20K","success_68K"]+cols].to_csv(args.out/"matched_evals.csv",index=False)
# Summaries
P=D[D.all_public]
S={"data":{"episodes":len(D),"frames":len(ep),"all_public":int(D.all_public.sum()),"all_original":int(D.all_original.sum()),"mixed_or_other":int((~D.all_public&~D.all_original).sum()),
    "per_color_public":{c:int((D[c+"_cell"]!="outside").sum()) for c in colors},
    "cell_counts":{c:D[c+"_cell"].value_counts().sort_index().to_dict() for c in colors+("light",)},
    "public_position_combos":int(P.position_tuple.nunique()),"public_joint_combos":int(P.joint_tuple.nunique()),
    "task_counts":D.task_index.value_counts().sort_index().to_dict(),"grasp_orders":D.grasp_order.value_counts().to_dict()},
    "grasps":{"n":len(G),"raw_counts":D.raw_close_count.value_counts().to_dict(),"target_counts":G.target.value_counts().to_dict(),
    "target_lift_ge5":int((G.lift_cm>=5).sum()),"any_lift_ge5":int((G.max_any_lift_cm>=5).sum()),"empty_width_lt5":int((G.width_mm<5).sum()),
    "lifted_color_match":int((G.target==G.max_lift_color).sum()),
    "median_metrics":G.groupby("target")[["xy_cm","dz_cm","width_mm","lift_cm","speed_cms","t_close"]].median().round(3).to_dict(orient="index"),
    "metrics_by_target_and_region":G.groupby(["target","all_public"])[["xy_cm","dz_cm","width_mm","lift_cm","t_close"]].agg(["size","median"]).round(3).to_string()},
    "runs":{},"pairs":{"matched_n":len(pairs),"20k_success":int(pairs.success_20K.sum()),"68k_success":int(pairs.success_68K.sum()),
        "fail_to_pass":int(((pairs.success_20K==0)&(pairs.success_68K==1)).sum()),"pass_to_fail":int(((pairs.success_20K==1)&(pairs.success_68K==0)).sum())}}
for label in runs:
    T=R[R.run==label]; Q=T[T.all_public]; cols=["joint_nearest_dist","position_nearest_dist","lighting_nearest_dist","joint_3nn_mean_dist","green_nearest_cm","blue_nearest_cm","red_nearest_cm"]
    S["runs"][label]={"n":len(T),"success_n":int(T.success.sum()),"all_public":int(T.all_public.sum()),
        "joint_combo_matches":int((Q.joint_combo_demo_count>0).sum()),"position_combo_matches":int((Q.position_combo_demo_count>0).sum()),
        "combo_summary":Q.groupby(Q.joint_combo_demo_count>0).success.agg(["size","sum"]).to_dict(orient="index"),
        "medians":T.groupby("success")[cols].median().round(4).to_dict(orient="index"),
        "ranges":T[cols].agg(["min","max"]).round(4).to_dict()}
# Per-cell quality (descriptive: one grasp per color if target inferred)
quality=G.groupby(["target","target_cell"]).agg(grasp_n=("k","count"),median_xy_cm=("xy_cm","median"),median_dz_cm=("dz_cm","median"),median_lift_cm=("lift_cm","median"),median_width_mm=("width_mm","median")).reset_index()
quality.to_csv(args.out/"grasp_quality_by_cell.csv",index=False)
# Plot training initial positions vs E3 official68k results and light values.
E=R[R.run=="68K-official"]
fig,axs=plt.subplots(2,2,figsize=(12,10),constrained_layout=True)
for ax,c in zip(axs.ravel()[:3],colors):
    b=bounds[c]; ax.scatter(D[c+"_x"],D[c+"_y"],c="#8193a6",s=23,alpha=.65,label="83 demonstrations")
    for val,mark,cc,label in [(1,"o","#16865d","Episode passed"),(0,"x","#ba4c40","Episode failed")]:
        x=E[E.success==val]; ax.scatter(x[c+"_x"],x[c+"_y"],marker=mark,c=cc,s=65,label=label)
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((b[0],b[2]),b[1]-b[0],b[3]-b[2],fill=False,lw=1.5,color="#272727"))
    ax.plot([(b[0]+b[1])/2]*2,[b[2],b[3]],ls="--",c=".5");ax.plot([b[0],b[1]],[(b[2]+b[3])/2]*2,ls="--",c=".5")
    ax.set(title=c.capitalize()+" block",xlabel="X (m)",ylabel="Y (m)");ax.set_aspect("equal",adjustable="datalim")
    ax.legend(fontsize=8)
ax=axs.ravel()[3];ax.scatter(D.light_intensity,D.light_temperature,c="#8193a6",s=23,alpha=.65,label="83 demonstrations")
for val,mark,cc,label in [(1,"o","#16865d","Episode passed"),(0,"x","#ba4c40","Episode failed")]:
    x=E[E.success==val];ax.scatter(x.light_intensity,x.light_temperature,marker=mark,c=cc,s=65,label=label)
for v in np.linspace(2500,8000,4):ax.axvline(v,color=".65",ls="--",lw=.8)
for v in np.linspace(3000,6500,4):ax.axhline(v,color=".65",ls="--",lw=.8)
ax.set(title="Rect light",xlabel="Intensity (logged units)",ylabel="Color temperature (K)");ax.legend(fontsize=8)
fig.suptitle("V2 demonstrations vs official 68K - initial scene conditions",fontsize=16)
fig.savefig(args.out/"coverage_and_outcomes.png",dpi=160);plt.close(fig)
# Paired sample nearest-scene metric vs outcome (not proof of causation).
fig,axs=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
for ax,c,title in zip(axs,["position_nearest_dist","lighting_nearest_dist","joint_nearest_dist"],["Position only","Light only","Joint position + light"]):
    groups=[E[E.success==v][c].to_numpy() for v in (0,1)]
    ax.boxplot(groups,tick_labels=["Failed (11)","Passed (9)"],showfliers=False)
    for k,arr in enumerate(groups):
        ax.scatter(np.full(len(arr),k+1)+np.linspace(-.08,.08,len(arr)),arr,s=25,c=["#ba4c40","#16865d"][k])
    ax.set_title(title);ax.set_ylabel("Nearest demo, grid-cell units")
fig.suptitle("Distance to closest training demonstration (official 68K)")
fig.savefig(args.out/"nearest_demo_distances.png",dpi=160);plt.close(fig)
# summary JSON with native values (numpy ints).
def native(o):
    if isinstance(o,np.generic):return o.item()
    raise TypeError(type(o))
(args.out/"summary.json").write_text(json.dumps(S,ensure_ascii=False,indent=2,default=native))
print(json.dumps(S,ensure_ascii=False,indent=2,default=native))
