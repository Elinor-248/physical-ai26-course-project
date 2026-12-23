"""Build a manifest for D2 from actual E3 official 68K scene logs (not a simulator)."""
import json, argparse
from pathlib import Path
import numpy as np
import pandas as pd
ap=argparse.ArgumentParser()
ap.add_argument("--source",type=Path,required=True)
ap.add_argument("--metrics",type=Path,required=True)
ap.add_argument("--out",type=Path,required=True)
args=ap.parse_args()
rows=[json.loads(l) for l in args.source.read_text().splitlines() if l.strip()]
header=next(r for r in rows if r["type"]=="header")
eps=[r for r in rows if r["type"]=="episode"]
M=pd.read_csv(args.metrics)
M=M[M.run=="68K-official"].set_index("episode").sort_index()
features=[c+"_"+a for c in ("green","blue","red") for a in "xy"]+["light_intensity","light_temperature"]
X=M[features].to_numpy()/np.array([.03]*6+[5500/3,3500/3])
# Screening deliberately balanced 4 prior passes/4 prior fails. Start at the closest
# joint nearest-demo distance in each class, then diversify via maximin scene distance.
selected=[]
for val in (0,1):
    ids=np.flatnonzero(M.success.to_numpy()==val)
    chosen=[int(ids[np.argmin(M.iloc[ids].joint_nearest_dist.to_numpy())])]
    while len(chosen)<4:
        rest=np.array([k for k in ids if k not in chosen])
        distance=np.linalg.norm(X[rest,None,:]-X[chosen][None,:,:],axis=2).min(axis=1)
        chosen.append(int(rest[np.argmax(distance)]))
    selected+=list(M.index[chosen].astype(int))
selected=sorted(selected)
scenes=[{"scene_id":f"E3-{int(r['episode']):02d}","source_episode":int(r["episode"]),
         "object_position":r["factors"]["object_position"],
         "lighting":r["factors"]["lighting"],"instruction":r["instruction"]}
        for r in sorted(eps,key=lambda r:r["episode"])]
assert len(scenes)==20 and len(selected)==8 and len(set(selected))==8
body={"purpose":"D2 retrospective replay; not an implemented simulator input yet",
      "source_log":args.source.name,"eval_file":header["eval_file"],"eval_sha256":header["eval_sha256"],
      "source_seed":header["seed"],"source_num_envs":header["num_envs"],"episode_length_s":header["episode_length_s"],
      "robot_base":header["robot_base"],"fixed_objects":header["fixed_objects"],
      "screen_scene_ids":[f"E3-{x:02d}" for x in selected],
      "screen_selection_note":"Retrospective 4 prior successes and 4 failures; maximin diversity within each class. Do not report as unbiased test.",
      "notes":["Scene values are logged before simulation steps; do not feed ground truth to ACT.",
               "This manifest has no object orientation or simulator RNG state; use official task constants and verify actual post-reset factors.",
               "Full 20 are retrospective development cases; use fresh held-out official draws after parameter selection."],
      "scenes":scenes}
args.out.write_text(json.dumps(body,indent=2,ensure_ascii=False))
print("screen",selected,"status",M.loc[selected].status.to_dict())
