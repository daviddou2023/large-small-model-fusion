"""Low-cost falsification probes using real 7B proposals and explicit assumptions."""
import argparse
import copy
import csv
import json
import random
from pathlib import Path

from prototype import LocalModel, World, first_states, save_rows, score_one


def bits(obj):
    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) * 8


def summary(view, mode):
    v = copy.deepcopy(view)
    if mode == "full":
        return v
    if mode == "fixed":
        v["frontier"] = v["frontier"][:4]
        v["known_targets"] = v["known_targets"][:1]
    elif mode == "uniform":
        v["frontier"] = v["frontier"][::3][:8]
        v["known_targets"] = v["known_targets"][::2]
        v["known_blocked"] = v["known_blocked"][::2]
    elif mode == "task":
        v["known_targets"] = sorted(v["known_targets"], key=lambda t: (-t["priority"], t["deadline"]))[:2]
        v["frontier"] = sorted(v["frontier"], key=lambda c: min(abs(c[0]-a["cell"][0])+abs(c[1]-a["cell"][1]) for a in v["agents"]))[:8]
    return v


def run_info(model, out, count):
    rows = []
    for w in first_states(count, 4000):
        for mode in ("full", "fixed", "uniform", "task"):
            v = summary(w.view(), mode)
            used = bits(v)
            budget = 2400
            eligible = used <= budget
            reply = model.infer(v)
            proposed = reply["proposal"]
            latency = reply["infer_s"]
            diagnostic = score_one(w, proposed)
            result = diagnostic if eligible else score_one(w, w.rule())
            # A 256-bit task report competes for one 2560-bit uplink slot.
            report_delivered = int((used if eligible else 0) + 256 <= 2560)
            rows.append({"seed": w.seed, "mode": mode, "message_bits": used, "within_2400_bit_budget": eligible,
                         "task_report_delivered": report_delivered, "completed": result[0], "coverage": result[1],
                         "unbudgeted_completed": diagnostic[0], "unbudgeted_coverage": diagnostic[1],
                         "invalid": result[3], "inference_s": latency})
    save_rows(out / "information.csv", rows)


def repair_goal(w, proposal):
    if not isinstance(proposal, dict) or not isinstance(proposal.get("agent"), int) or proposal["agent"] not in range(3):
        return w.rule()
    i = proposal["agent"]
    if not isinstance(proposal.get("goal"), list) or len(proposal["goal"]) != 2:
        return w.rule()
    candidates = w.candidates()
    if not candidates:
        return w.rule()
    nearest = min(candidates, key=lambda c: (abs(c[0]-proposal["goal"][0]) + abs(c[1]-proposal["goal"][1]), abs(c[0]-w.pos[i][0])+abs(c[1]-w.pos[i][1])))
    return {"agent": i, "goal": nearest}


def run_repair(model, out, count):
    rows = []
    for w in first_states(count, 5000):
        original = model.infer(w.view())
        p = original["proposal"]
        if not isinstance(p, dict) or not isinstance(p.get("goal"), list) or len(p["goal"]) != 2:
            kind, injected = "format", None
        else:
            kind = "semantic"
            injected = {"agent": p["agent"], "goal": [7, 7] if p["goal"] != [7, 7] else [7, 6]}
        # All methods use World.apply's same final shield.
        methods = {"reject": w.rule(), "unified_planner": w.rule(), "local_repair": repair_goal(w, injected)}
        refreshed = model.infer(w.view())
        methods["requery"] = refreshed["proposal"]
        for mode, proposal in methods.items():
            metric = score_one(w, proposal)
            rows.append({"seed": w.seed, "conflict_type": kind, "mode": mode, "completed": metric[0],
                         "coverage": metric[1], "invalid": metric[3],
                         "extra_large_calls": int(mode == "requery"),
                         "extra_inference_s": refreshed["infer_s"] if mode == "requery" else 0})
    save_rows(out / "repair.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--output", default="results/probes")
    p.add_argument("--count", type=int, default=10)
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    model = LocalModel(args.model)
    model.infer(World.make(999).view())
    run_info(model, out, args.count)
    run_repair(model, out, args.count)
