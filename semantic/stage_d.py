"""Trace-driven 256-bit collaborative cell using recorded 7B parses and live 4B choices.

The saved stage C calls have exactly the same brief and map-summary input used here.
Their outputs and measured latency are replayed; dynamic onboard choices are live.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

from semantic.models import Model
from semantic.scene import Scene, oracle_intent, simulate, uniform_intent, validate_intent
from semantic.stage_a import bootstrap_diff
from semantic.stage_b2 import SYSTEM, available_candidates, prompt

TARGET_IDS = ("T1", "T2", "T3", "T4", "T5")
FIELD_WIDTH = {"regions": 16, "weights": 8, "no_go": 16, "deadlines": 6}
UPLINK_CAPACITY_BITS = 384
TASK_PACKET_BITS = 256


def load_c_traces():
    grouped = defaultdict(list)
    for line in Path("logs/raw.jsonl").open():
        r = json.loads(line)
        if r.get("stage") == "C" and 7000 <= r.get("seed", -1) < 7050:
            grouped[(r["seed"], bool(r["updated"]))].append(r)
    out = {}
    for key, rows in grouped.items():
        # The official C run contains a complete sequence for every seed/version.
        # Development runs use distinct seeds; future reruns must use a new source file.
        rows.sort(key=lambda r: r["attempt"])
        valid = next((r for r in rows if r["valid_schema"]), None)
        intent = validate_intent(valid["parsed"]) if valid else uniform_intent()
        out[key] = {"intent": intent, "latency_s": sum(r["latency_s"] for r in rows),
                    "calls": len(rows), "input_tokens": sum(r["input_tokens"] for r in rows),
                    "output_tokens": sum(r["output_tokens"] for r in rows),
                    "parse_fail": valid is None}
    assert len(out) == 100, f"expected 100 frozen stage C traces, found {len(out)}"
    return out


def json_bits(obj):
    return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()) * 8


def transmit(source, fields, limit_bits, base=None, metadata=False):
    """Encode ordered, quantized fields within a schema-bit cap and decode defaults."""
    result = copy.deepcopy(base if base is not None else uniform_intent())
    source_targets = {t["id"]: t for t in source["targets"]}
    target_map = {t["id"]: t for t in result["targets"]}
    payload = {"fields": fields, "targets": {}, "no_go_regions": []}
    remaining = limit_bits
    mode_bits = 0
    if metadata and remaining >= 14:
        result["valid_until_step"] = source["valid_until_step"]
        result["confidence"] = round(source["confidence"]*255)/255
        payload["valid_until_step"] = result["valid_until_step"]
        payload["confidence"] = result["confidence"]
        remaining -= 14; mode_bits += 14
    for field in fields:
        width = FIELD_WIDTH[field]
        if field == "no_go":
            for box in source["no_go_regions"]:
                if remaining < width:
                    break
                payload["no_go_regions"].append(box)
                remaining -= width; mode_bits += width
            if payload["no_go_regions"]:
                result["no_go_regions"] = copy.deepcopy(payload["no_go_regions"])
            continue
        for tid in TARGET_IDS:
            if remaining < width:
                break
            key = {"regions": "region", "weights": "weight", "deadlines": "deadline_step"}[field]
            value = source_targets[tid][key]
            if field == "weights":
                value = round(round(value*255)/255, 6)
            payload["targets"].setdefault(tid, {})[key] = value
            target_map[tid][key] = copy.deepcopy(value)
            remaining -= width; mode_bits += width
    return result, mode_bits, json_bits(payload), payload


def one_way_wire(source, budget):
    base = uniform_intent()
    quarter = budget // 4
    total_mode = total_online = 0
    payloads = []
    for field in ("regions", "weights", "no_go", "deadlines"):
        base, bits, online, payload = transmit(source, (field,), quarter, base)
        total_mode += bits; total_online += online; payloads.append(payload)
    return base, total_mode, total_online, payloads


def coarse_wire(source, budget):
    return transmit(source, ("weights",), budget//4, metadata=True)


def detail_wire(source, budget, base):
    # Four request bits share the refinement allocation.
    return transmit(source, ("no_go", "deadlines", "regions", "weights"), max(0,budget*3//4-4), base)


def choose_model(scene, intent, model, seed, tick, agent_id, candidates, cache, log, counters):
    if len(candidates) < 2:
        return candidates[0] if candidates else None
    pair = candidates[:2]
    key = (agent_id, tuple(c["target_id"] for c in pair), tick >= 20)
    if key in cache:
        prior = cache[key]
        if prior in (c["target_id"] for c in pair):
            return next(c for c in pair if c["target_id"] == prior)
    ordered = list(pair)
    random.Random(seed*100000+tick*10+agent_id).shuffle(ordered)
    result = model.choose_ab(SYSTEM, prompt(scene, agent_id, intent, ordered))
    letter = result["parsed"]
    valid = letter in ("A", "B")
    chosen = ordered["AB".index(letter)] if valid else pair[0]
    scores = result["logits_ab"]
    gap = abs(scores["A"]-scores["B"])
    counters["last_local_confidence"] = 1/(1+math.exp(-min(gap,50)))
    cache[key] = chosen["target_id"]
    counters["slm_calls"] += 1
    counters["slm_invalid"] += int(not valid)
    counters["slm_input_tokens"] += result["input_tokens"]
    counters["slm_output_tokens"] += result["output_tokens"]
    counters["slm_latencies"].append(result["latency_s"])
    counters["adopted"] += int(chosen["target_id"] != pair[0]["target_id"])
    log.write(json.dumps({"stage": "D", "seed": seed, "step": tick, "agent": agent_id,
                          "condition": counters["condition"], "budget": counters["budget"],
                          "model": model.location,
                          "mapping": {letter: c["target_id"] for letter,c in zip("AB",ordered)},
                          "valid_choice": valid, **result}, ensure_ascii=False)+"\n")
    log.flush()
    return chosen


def run_semantic_episode(seed, condition, budget, model, traces, log,
                         update_enabled=True, no_brief=False):
    scene = Scene(seed, 12, update_enabled=update_enabled)
    initial = traces[(seed, False)] if not no_brief else {"intent":uniform_intent(),"latency_s":0,
        "calls":0,"input_tokens":0,"output_tokens":0,"parse_fail":False}
    updated = traces[(seed, True)] if update_enabled and not no_brief else initial
    one, one_bits, one_online, _ = one_way_wire(initial["intent"], budget)
    coarse, coarse_bits, coarse_online, _ = coarse_wire(initial["intent"], budget)
    # The whole episode shares one budget: coarse plus requested initial and update fields.
    detail, detail_bits, detail_online, _ = transmit(initial["intent"], ("no_go",), min(32,budget*3//8-4), coarse)
    update_arrival = 20 + math.ceil(updated["latency_s"]/.35) + 1
    update_limit = min(86, max(0,budget-coarse_bits-detail_bits-8))
    update_detail, ud_bits, ud_online, _ = transmit(updated["intent"], ("weights","no_go"),
                                                   update_limit, detail, metadata=True)
    active = [None]*3
    cache = {}
    counters = {"condition": condition, "budget": budget, "slm_calls": 0, "slm_invalid": 0,
                "slm_input_tokens": 0, "slm_output_tokens": 0, "slm_latencies": [],
                "adopted": 0, "mode_bits": 0, "online_bits": 0,
                "last_local_confidence": .5,
                "task_packets_delivered": 0, "stale_steps": 0, "no_semantic_steps": 0,
                "cloud_calls": initial["calls"] if condition != "slm_oracle" else 0,
                "cloud_input_tokens": initial["input_tokens"] if condition != "slm_oracle" else 0,
                "cloud_output_tokens": initial["output_tokens"] if condition != "slm_oracle" else 0,
                "parse_fail": int(initial["parse_fail"])}
    old = uniform_intent()
    hits = [0, 0]
    for tick in range(60):
        msg_mode = msg_online = 0
        if condition == "slm_oracle":
            intent = oracle_intent(tick>=20)
        elif condition == "one_way":
            if tick == 0:
                msg_mode,msg_online=one_bits,one_online
            intent = old if tick == 0 else one
        else:
            if tick == 0:
                msg_mode,msg_online=coarse_bits,coarse_online
                intent = old
            elif tick == 1:
                intent = coarse
                msg_mode,msg_online=detail_bits+4,detail_online+json_bits({"request":"detail"})
            elif tick < 20 or not update_enabled:
                intent = detail
            elif tick == 20:
                # Update request starts the recorded 7B parse; response arrives after measured latency.
                intent = detail
                msg_mode,msg_online=4,json_bits({"request":"updated_intent"})
                counters["cloud_calls"] += updated["calls"]
                counters["cloud_input_tokens"] += updated["input_tokens"]
                counters["cloud_output_tokens"] += updated["output_tokens"]
                counters["parse_fail"] += int(updated["parse_fail"])
            elif tick == update_arrival and update_enabled:
                intent = update_detail
                msg_mode,msg_online=ud_bits+4,ud_online+json_bits({"request":"detail"})
            elif tick > update_arrival and update_enabled:
                intent = update_detail
            else:
                intent = detail
            if update_enabled and 20 <= tick < update_arrival:
                counters["stale_steps"] += 1
                if condition == "contract":
                    intent = uniform_intent()
                else:
                    age = tick-20
                    remaining_value = math.exp(-age/20)*(hits[0]+1)/(hits[1]+2)
                    local_confidence = counters["last_local_confidence"]
                    if remaining_value < local_confidence:
                        intent = uniform_intent()
        if intent == uniform_intent():
            counters["no_semantic_steps"] += 1
        counters["mode_bits"] += msg_mode
        counters["online_bits"] += msg_online
        counters["task_packets_delivered"] += int(msg_mode+TASK_PACKET_BITS <= UPLINK_CAPACITY_BITS)
        if ((update_enabled and tick == 20) or
            (tick == 2 and condition.startswith("contract")) or
            (update_enabled and tick == update_arrival and condition.startswith("contract"))):
            active = [None]*3
        reserved = set()
        actions = []
        for agent_id in range(3):
            choices = available_candidates(scene, agent_id, intent, reserved)
            if not choices:
                active[agent_id] = None; actions.append(None); continue
            committed = next((c for c in choices if c["target_id"] == active[agent_id]), None)
            chosen = committed or choose_model(scene,intent,model,seed,tick,agent_id,choices,cache,log,counters)
            if chosen is not None:
                active[agent_id] = chosen["target_id"]
                reserved.add(chosen["target_id"])
            actions.append(chosen)
        before = len(scene.completed)
        scene.advance(actions,intent,stale=20<=tick<update_arrival and condition.startswith("contract"))
        hits[0] += int(len(scene.completed)>before)
        hits[1] += 1
    metric = scene.metrics()
    latency = sorted(counters.pop("slm_latencies"))
    counters["slm_latency_p50_s"] = statistics.median(latency) if latency else 0
    counters["slm_latency_p95_s"] = latency[int(.95*(len(latency)-1))] if latency else 0
    return {"seed":seed,"condition":condition,"budget":budget,**metric,**counters,
            "task_delivery_rate":counters["task_packets_delivered"]/60,
            "update_arrival_step":update_arrival if condition.startswith("contract") else None}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--budget",type=int,default=256,choices=(64,128,256,512))
    p.add_argument("--seed",type=int,default=7000)
    p.add_argument("--count",type=int,default=50)
    p.add_argument("--model",default="models/Qwen3-4B-Instruct-2507")
    p.add_argument("--output",default="results/semantic/stage_d_256")
    args=p.parse_args();start=time.perf_counter();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    traces=load_c_traces();model=Model(args.model)
    rows=[]
    with Path("logs/raw.jsonl").open("a") as log:
        for seed in range(args.seed,args.seed+args.count):
            for condition in ("rule_no_brief","rule_oracle_brief","slm_oracle","one_way","contract","contract_value"):
                if condition.startswith("rule_"):
                    metric=simulate(seed,condition,inspection_steps=12)
                    row={"seed":seed,"condition":condition,"budget":args.budget,**metric,
                         "model_calls":0,"mode_bits":0,"online_bits":0,"task_delivery_rate":1.0}
                else:
                    row=run_semantic_episode(seed,condition,args.budget,model,traces,log)
                rows.append(row)
            with (out/"episodes.csv").open("w",newline="") as f:
                keys=list(dict.fromkeys(k for row in rows for k in row))
                w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
            print(seed,[(r["condition"],round(r["weighted_completion"],3)) for r in rows[-6:]],flush=True)
    summary={"seed_count":args.count,"budget":args.budget,"executor_model":args.model,
             "conditions":{c:statistics.mean(r["weighted_completion"] for r in rows if r["condition"]==c)
                           for c in sorted(set(r["condition"] for r in rows))},
             "wall_seconds":time.perf_counter()-start,"trace_source":"stage C exact-input 7B calls",
             "llm_only_status":"run separately with live state-dependent 7B calls"}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__": main()
