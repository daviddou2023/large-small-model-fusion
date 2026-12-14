"""Fresh 7B parses for the ablation whose brief has no step-20 update."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from semantic.models import Model
from semantic.scene import brief, map_summary, uniform_intent, validate_intent
from semantic.stage_c import SYSTEM


def ablated_input(seed):
    instruction = brief(seed,False).replace(
        "This initial order expires at step 20.","This order remains valid through step 60."
    )
    summary = map_summary(seed)
    summary["smoke_rule"] = "The southwest-wind northeast plume bounds are rows 0 to 1, columns 6 to 10."
    return json.dumps({"map_summary":summary,"current_step":0,"brief":instruction},ensure_ascii=False)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="/home/inet/projects/llm_tuning/Models/Qwen2.5-7B-Instruct")
    p.add_argument("--seed",type=int,default=7000)
    p.add_argument("--count",type=int,default=50)
    p.add_argument("--output",default="results/semantic/stage_e_no_update_parse")
    args=p.parse_args();start=time.perf_counter();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    model=Model(args.model);rows=[]
    with Path("logs/raw.jsonl").open("a") as log:
        for seed in range(args.seed,args.seed+args.count):
            prompt=ablated_input(seed)
            attempts=[]
            for attempt in (1,2):
                result=model.call(SYSTEM,prompt,768)
                try:
                    intent=validate_intent(result["parsed"]);valid=True;error=""
                except (ValueError,TypeError) as exc:
                    intent=None;valid=False;error=str(exc)
                log.write(json.dumps({"stage":"E_no_update_parse","seed":seed,"attempt":attempt,
                                      "model":args.model,"valid_schema":valid,"error":error,**result},ensure_ascii=False)+"\n")
                log.flush();attempts.append(result)
                if valid:break
                prompt+="\nSchema error: "+error+". Retry once. Output JSON only."
            if intent is None:intent=uniform_intent()
            rows.append({"seed":seed,"parse_fail":int(not valid),"calls":len(attempts),
                         "latency_s":sum(x["latency_s"] for x in attempts),
                         "input_tokens":sum(x["input_tokens"] for x in attempts),
                         "output_tokens":sum(x["output_tokens"] for x in attempts),
                         "intent":json.dumps(intent,ensure_ascii=False)})
            with (out/"parsed.csv").open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            print(seed,int(not valid),flush=True)
    (out/"summary.json").write_text(json.dumps({"count":len(rows),"failures":sum(r["parse_fail"] for r in rows),
                                                 "wall_seconds":time.perf_counter()-start},indent=2)+"\n")


if __name__=="__main__": main()
