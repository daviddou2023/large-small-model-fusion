"""Ablations after the 256-bit main cell: structured brief, no update, no budget cap."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from semantic.models import Model
from semantic.scene import oracle_intent, uniform_intent
from semantic.stage_d import load_c_traces, run_semantic_episode


def no_update_traces(path):
    source={}
    for r in csv.DictReader(open(path)):
        seed=int(r["seed"])
        source[(seed,False)]={"intent":json.loads(r["intent"]),"latency_s":float(r["latency_s"]),
                              "calls":int(r["calls"]),"input_tokens":int(r["input_tokens"]),
                              "output_tokens":int(r["output_tokens"]),"parse_fail":bool(int(r["parse_fail"]))}
    return source


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--ablation",choices=("structured","no_update","unlimited"),required=True)
    p.add_argument("--seed",type=int,default=7000)
    p.add_argument("--count",type=int,default=50)
    p.add_argument("--model",default="models/Qwen3-4B-Instruct-2507")
    p.add_argument("--output")
    args=p.parse_args();start=time.perf_counter()
    out=Path(args.output or f"results/semantic/stage_e_{args.ablation}");out.mkdir(parents=True,exist_ok=True)
    model=Model(args.model)
    if args.ablation=="no_update":
        traces=no_update_traces("results/semantic/stage_e_no_update_parse/parsed.csv")
    else:
        traces=load_c_traces()
    if args.ablation=="structured":
        traces={(seed,updated):{"intent":oracle_intent(updated),"latency_s":0,"calls":0,
                                "input_tokens":0,"output_tokens":0,"parse_fail":False}
                for seed in range(args.seed,args.seed+args.count) for updated in (False,True)}
    budget=512 if args.ablation=="unlimited" else 256
    rows=[]
    with Path("logs/raw.jsonl").open("a") as log:
        for seed in range(args.seed,args.seed+args.count):
            for condition in ("one_way","contract","contract_value"):
                row=run_semantic_episode(seed,condition,budget,model,traces,log,
                                         update_enabled=args.ablation!="no_update")
                row["ablation"]=args.ablation
                rows.append(row)
            with (out/"episodes.csv").open("w",newline="") as f:
                keys=list(dict.fromkeys(k for row in rows for k in row))
                w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
            print(seed,[(r["condition"],round(r["weighted_completion"],3)) for r in rows[-3:]],flush=True)
    summary={"ablation":args.ablation,"seed_count":args.count,"budget":budget,
             "means":{c:statistics.mean(r["weighted_completion"] for r in rows if r["condition"]==c)
                      for c in ("one_way","contract","contract_value")},
             "wall_seconds":time.perf_counter()-start}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":main()
