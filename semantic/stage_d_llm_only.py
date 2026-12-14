"""Live centralized 7B baseline under a 0.35-second step clock."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from semantic.models import Model, json_object
from semantic.scene import Scene, brief, map_summary, uniform_intent


SYSTEM = ("You are the cloud emergency inspection controller. Read the current natural-language "
          "brief and labeled map, then directly assign one of T1,T2,T3,T4,T5 to each of the "
          "three drones. Respect the changed priority, deadlines and no-go zones. "
          "Output only JSON: {\"choices\":[\"T1\",\"T2\",\"T3\"]}. "
          "Return exactly three target IDs, one per drone, with no duplicates.")


def user_input(seed, tick, scene):
    return json.dumps({"step":tick,"brief":brief(seed,tick>=20),"map_summary":map_summary(seed),
                       "local_map":scene.local_view()},ensure_ascii=False,separators=(",",":"))


def parse_assignment(result):
    value=result["parsed"]
    choices=value.get("choices") if isinstance(value,dict) else None
    if not isinstance(choices,list) or len(choices)!=3 or len(set(choices))!=3:
        return None
    if any(x not in ("T1","T2","T3","T4","T5") for x in choices):
        return None
    return choices


def run(seed,model,log):
    scene=Scene(seed,12)
    latest=None
    attempted=served=busy=invalid=0
    input_tokens=output_tokens=0
    mode_bits=online_bits=0
    latencies=[]
    deadline=time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=None
        for tick in range(60):
            remaining=deadline-time.perf_counter()
            if remaining>0:
                time.sleep(remaining)
            if future is not None and future.done():
                result=future.result()
                served+=1
                input_tokens+=result["input_tokens"]
                output_tokens+=result["output_tokens"]
                latencies.append(result["latency_s"])
                parsed=parse_assignment(result)
                invalid+=int(parsed is None)
                if parsed is not None:
                    latest=parsed
                    mode_bits+=9
                    online_bits+=len(result["raw"].encode())*8
                log.write(json.dumps({"stage":"D_llm_only","seed":seed,"completed_before_step":tick,
                                      "model":model.location,"valid_assignment":parsed is not None,
                                      **result},ensure_ascii=False)+"\n")
                log.flush()
                future=None
            attempted+=1
            if future is None:
                future=pool.submit(model.call,SYSTEM,user_input(seed,tick,scene),64)
            else:
                busy+=1
            intent=uniform_intent()
            def chooser(world,agent_id,_intent,candidates):
                if latest is None:
                    return max(range(5),key=lambda i:candidates[i]["expected_gain"])
                return next((i for i,c in enumerate(candidates) if c["target_id"]==latest[agent_id]),None)
            actions,_=scene.select(intent,chooser)
            scene.advance(actions,intent,stale=tick>=20)
            deadline+=.35
        if future is not None:
            # Running inference may finish after the episode; record it as late, never apply it.
            result=future.result()
            served+=1
            input_tokens+=result["input_tokens"]
            output_tokens+=result["output_tokens"]
            latencies.append(result["latency_s"])
            log.write(json.dumps({"stage":"D_llm_only","seed":seed,"completed_after_episode":True,
                                  "model":model.location,**result},ensure_ascii=False)+"\n")
            log.flush()
    latencies.sort()
    return {"seed":seed,"condition":"llm_only","budget":256,**scene.metrics(),
            "cloud_requests":attempted,"cloud_calls":served,"cloud_busy_drops":busy,
            "invalid_assignments":invalid,"cloud_input_tokens":input_tokens,
            "cloud_output_tokens":output_tokens,
            "cloud_latency_p50_s":statistics.median(latencies) if latencies else 0,
            "cloud_latency_p95_s":latencies[int(.95*(len(latencies)-1))] if latencies else 0,
            "mode_bits":mode_bits,"online_bits":online_bits,
            "task_delivery_rate":1.0}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="/home/inet/projects/llm_tuning/Models/Qwen2.5-7B-Instruct")
    p.add_argument("--seed",type=int,default=7000)
    p.add_argument("--count",type=int,default=50)
    p.add_argument("--output",default="results/semantic/stage_d_256_llm_only")
    args=p.parse_args();start=time.perf_counter();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    model=Model(args.model)
    rows=[]
    with Path("logs/raw.jsonl").open("a") as log:
        for seed in range(args.seed,args.seed+args.count):
            rows.append(run(seed,model,log))
            with (out/"episodes.csv").open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            print(seed,rows[-1]["weighted_completion"],rows[-1]["cloud_calls"],flush=True)
    summary={"count":len(rows),"completion_mean":statistics.mean(r["weighted_completion"] for r in rows),
             "cloud_calls":sum(r["cloud_calls"] for r in rows),"busy_drops":sum(r["cloud_busy_drops"] for r in rows),
             "wall_seconds":time.perf_counter()-start}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__": main()
