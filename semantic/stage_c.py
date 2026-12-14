"""Stage C: fifty brief variants, genuine 7B semantic parsing with retry."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
import random
from pathlib import Path

from semantic.models import Model
from semantic.scene import Scene, brief, cells, iou, map_summary, oracle_intent, uniform_intent, validate_intent


SYSTEM = """You are a cloud semantic planner. Parse an emergency inspection brief into structured intent.
Use the labeled landmark map to ground each semantic target description to its rectangular region. Convert priority statements to numeric weights, deadlines to step numbers, and wind/plume/bridge restrictions to no-go rectangles. For an update, the latest clause overrides the old clause. Do not invent undiscovered exact target cells. Respect no-go constraints. Output only JSON with exactly these keys: targets (five entries with id, region [r0,c0,r1,c1], weight, deadline_step, description), no_go_regions (list of rectangles), valid_until_step, confidence. Coordinates are 0-based inclusive, from 0 to 15. All weights and confidence are between 0 and 1.
Example on a separate 6x6 map: landmarks in this order: A = clinic at [0,0,1,1], B = water tower at [3,4,4,5]. Brief: Inspect the water tower urgently, weight 0.8, by step 12; avoid smoke [2,2,2,3]. Correct target (the second landmark): {"id":"B","region":[3,4,4,5],"weight":0.8,"deadline_step":12,"description":"water tower"}. The no-go list is [[2,2,2,3]]. This is only an example; the real map has five targets and 16x16 cells."""


def user_prompt(seed, updated):
    return json.dumps({"map_summary":map_summary(seed),"current_step":20 if updated else 0,
                       "brief":brief(seed, updated)},ensure_ascii=False)


def parse_once(model, seed, updated, log, model_path):
    user = user_prompt(seed,updated)
    for attempt in (1,2):
        result=model.call(SYSTEM,user,768)
        try:
            intent=validate_intent(result["parsed"])
            valid=True;error=""
        except (ValueError,TypeError) as exc:
            intent=None;valid=False;error=str(exc)
        log.write(json.dumps({"stage":"C","seed":seed,"updated":updated,"attempt":attempt,
                              "model":model_path,"valid_schema":valid,"error":error,**result},ensure_ascii=False)+"\n")
        log.flush()
        if valid:
            return intent,False,attempt
        user += "\nYour previous response failed schema validation: "+error+". Retry once with only valid JSON."
    return uniform_intent(),True,2


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="/home/inet/projects/llm_tuning/Models/Qwen2.5-7B-Instruct")
    p.add_argument("--seed",type=int,default=7000)
    p.add_argument("--count",type=int,default=50)
    p.add_argument("--output",default="results/semantic/stage_c")
    args=p.parse_args();start=time.perf_counter();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    model=Model(args.model)
    rows=[];targets=[]
    with Path("logs/raw.jsonl").open("a") as log:
        for seed in range(args.seed,args.seed+args.count):
            scene=Scene(seed,12)
            for updated in (False,True):
                predicted,failed,attempts=parse_once(model,seed,updated,log,args.model)
                truth=oracle_intent(updated)
                gt={t["id"]:t for t in truth["targets"]}
                landing=[];weight_l1=[]
                for t in predicted["targets"]:
                    correct=int(scene._truth[t["id"]] in cells(t["region"]))
                    landing.append(correct)
                    weight_l1.append(abs(t["weight"]-gt[t["id"]]["weight"]))
                    targets.append({"seed":seed,"updated":int(updated),"id":t["id"],
                                    "region":json.dumps(t["region"]),"truth_region":json.dumps(gt[t["id"]]["region"]),
                                    "contains_true_target":correct,"weight":t["weight"],
                                    "true_weight":gt[t["id"]]["weight"],"weight_abs_error":weight_l1[-1],
                                    "deadline":t["deadline_step"],"true_deadline":gt[t["id"]]["deadline_step"]})
                rows.append({"seed":seed,"updated":int(updated),"parse_fail":int(failed),"attempts":attempts,
                             "landing_accuracy":statistics.mean(landing),"priority_l1_mean":statistics.mean(weight_l1),
                             "no_go_iou":iou(predicted["no_go_regions"],truth["no_go_regions"]),
                             "predicted_intent":json.dumps(predicted,ensure_ascii=False)})
            print(seed,rows[-2]["landing_accuracy"],rows[-1]["landing_accuracy"],flush=True)
            with (out/"briefs.csv").open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (out/"targets.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(targets[0]));w.writeheader();w.writerows(targets)
    summary={"briefs":len(rows),"seed_count":args.count,"landing_accuracy":statistics.mean(r["landing_accuracy"] for r in rows),
             "priority_l1_mean":statistics.mean(r["priority_l1_mean"] for r in rows),
             "no_go_iou_mean":statistics.mean(r["no_go_iou"] for r in rows),
             "parse_fail_rate":statistics.mean(r["parse_fail"] for r in rows),
             "gate_pass":statistics.mean(r["landing_accuracy"] for r in rows)>.7,
             "wall_seconds":time.perf_counter()-start,"model_load_s":model.load_seconds}
    rng=random.Random(20261214)
    for key in ("landing_accuracy","priority_l1_mean","no_go_iou"):
        values=[float(r[key]) for r in rows]
        draws=sorted(statistics.mean(rng.choices(values,k=len(values))) for _ in range(1000))
        summary[key+"_ci95"]=[statistics.mean(values),draws[24],draws[974]]
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__": main()
