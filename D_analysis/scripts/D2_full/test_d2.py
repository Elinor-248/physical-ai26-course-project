"""Offline tests with mock event configs and synthetic rollout traces."""
import unittest,json,copy,tempfile,csv,hashlib,types
from pathlib import Path
import replay_support as r
from summarize_d2 import validate_and_summarize
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/"D2_scene_manifest.json"
def facts(scene):return {"object_position":copy.deepcopy(scene["object_position"]),"lighting":copy.deepcopy(scene["lighting"])}
def reset_objects_apart():pass
def randomize_light():pass
def choose_object_references():pass
def reset_all():pass
def evt(f):return SimpleNamespace(func=f,mode="reset",params={"old":1})

class TestReplay(unittest.TestCase):
    def setUp(self):self.c=r.ReplayController(MANIFEST,"screen",4)
    def test_subsets(self):
        self.assertEqual(self.c.scene_ids,["E3-00","E3-03","E3-07","E3-10","E3-13","E3-14","E3-17","E3-19"])
        self.assertEqual(len(r.ReplayController(MANIFEST,"full",4).scenes),20)
    def test_invalid_batch(self):
        with self.assertRaises(ValueError):r.ReplayController(MANIFEST,"screen",3)
        with self.assertRaises(ValueError):self.c.set_batch(1)
    def test_readback_good(self):
        for n in (0,4):
            self.c.set_batch(n)
            expected=self.c.batch
            result=self.c.verify([facts(s) for s in expected],[s["instruction"] for s in expected])
            self.assertEqual(len(result),4)
            self.assertEqual(result[0]["max_abs_position_error_m"],0)
    def test_readback_wrong_xyz(self):
        f=[facts(s) for s in self.c.batch]
        f[0]["object_position"]["green_block"][0]+=.01
        with self.assertRaisesRegex(RuntimeError,"green_block"):self.c.verify(f,[s["instruction"] for s in self.c.batch])
    def test_readback_wrong_light(self):
        f=[facts(s) for s in self.c.batch]
        f[2]["lighting"]["rect_light"][1]+=10
        with self.assertRaisesRegex(RuntimeError,"light"):self.c.verify(f,[s["instruction"] for s in self.c.batch])
    def test_readback_wrong_instruction(self):
        with self.assertRaisesRegex(RuntimeError,"instruction"):self.c.verify([facts(s) for s in self.c.batch],["bad"]*4)
    def test_event_patch(self):
        orig=evt(reset_all)
        cfg=SimpleNamespace(events=SimpleNamespace(reset_all=orig,obj=evt(reset_objects_apart),light=evt(randomize_light),text=evt(choose_object_references)))
        names=r.replace_reset_events(cfg,self.c)
        self.assertEqual(set(names.values()),{"obj","light","text"})
        self.assertIs(cfg.events.obj.func,r.replay_positions)
        self.assertIs(cfg.events.light.func,r.replay_light)
        self.assertIs(cfg.events.text.func,r.replay_instruction)
        self.assertEqual(cfg.events.reset_all.params,{"old":1})
        self.assertIs(cfg.events.reset_all.func,reset_all)
        self.assertEqual(cfg.events.obj.params,{})
    def test_missing_event_fails_closed(self):
        with self.assertRaises(RuntimeError):r.replace_reset_events(SimpleNamespace(events=SimpleNamespace(obj=evt(reset_objects_apart))),self.c)
    def test_fixed_pose_sign_and_error(self):
        a=self.c.manifest["robot_base"]
        b=copy.deepcopy(a);b["rot"]=[-v for v in a["rot"]]
        r.verify_fixed_pose(b,a,"test")
        b["pos"][0]+=.01
        with self.assertRaises(RuntimeError):r.verify_fixed_pose(b,a,"test")
    def test_source_hash_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"changed.py";p.write_text("changed")
            with self.assertRaises(RuntimeError):r.check_eval_source(p,self.c.manifest)
    def test_checkpoint_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"config.json";p.write_text("{}")
            a=r.checkpoint_bundle_sha256(tmp);p.write_text('{"change":true}')
            self.assertNotEqual(a,r.checkpoint_bundle_sha256(tmp))
    def test_instruction_auto_reset_reuses_scene(self):
        r._ACTIVE=self.c
        forms={"name":next(s["instruction"] for s in self.c.scenes if "bridge" in s["instruction"]),
               "color":next(s["instruction"] for s in self.c.scenes if "green object" in s["instruction"])}
        cfg=SimpleNamespace(reference_weights={"name":.5,"color":.5},reference_text=lambda form:forms[form])
        env=SimpleNamespace(cfg=cfg,num_envs=4)
        r.replay_instruction(env,None)
        saved=env.object_reference_forms.copy()
        r.replay_instruction(env,[3])
        self.assertEqual(saved,env.object_reference_forms)
        self.c.set_batch(4)
        r.replay_instruction(env,None)
        self.assertEqual([forms[x] for x in env.object_reference_forms],[s["instruction"] for s in self.c.batch])
    def test_summary_valid_and_aborted(self):
        # Explicitly synthetic fixtures: check parser, never claim simulation outcome.
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp); h={"type":"header","replay_subset":"screen","num_envs":4,"seed":42,
                  "replay_scene_ids":self.c.scene_ids,"replay_manifest_sha256":hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                  "eval_sha256":self.c.manifest["eval_sha256"],"episode_length_s":60,
                  "policy_action_horizon":100,"checkpoint_model_sha256":"test","checkpoint_bundle_sha256":"test",
                  "fixed_objects":self.c.manifest["fixed_objects"]}
            logs=[h];readback=[];trace=[]
            for n,s in enumerate(self.c.scenes):
                status="succeeded" if n%2==0 else "failed"
                logs.append({"type":"episode","episode":n,"status":status,"factors":facts(s),"instruction":s["instruction"]})
                readback.append({"scene_id":s["scene_id"],"actual_factors":facts(s),"instruction":s["instruction"]})
                for k in range(61):
                    row={"episode":n,"step":k,"time_s":k/60,"is_last":int(k==60),"outcome":status,
                         "gripper_command":-1,"gripper_width_m":.03}
                    for c in ("green","blue","red"):
                        row.update({f"{c}_x":3.4,f"{c}_y":.8,f"{c}_z":.4+(0.1 if c=="green" and k>=45 else 0),f"{c}_xy_distance_m":.01 if c=="green" else .1})
                    trace.append(row)
            (path/"rollout.jsonl").write_text("\n".join(map(json.dumps,logs)))
            (path/"scene_readback.jsonl").write_text("\n".join(map(json.dumps,readback)))
            with (path/"trajectory.csv").open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(trace[0]));w.writeheader();w.writerows(trace)
            header,rows=validate_and_summarize(path,MANIFEST)
            self.assertEqual(sum(x["success"] for x in rows),4)
            self.assertEqual(sum(x["green_first_lift_ok"] for x in rows),8)
            logs[-1]["status"]="aborted"
            (path/"rollout.jsonl").write_text("\n".join(map(json.dumps,logs)))
            with self.assertRaisesRegex(ValueError,"Aborted"):validate_and_summarize(path,MANIFEST)
if __name__=="__main__":
    unittest.main(verbosity=2)
