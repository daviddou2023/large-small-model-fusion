"""Stage B2: filtered two-choice onboard executor with paired rule references."""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import time
from pathlib import Path

from semantic.models import Model
from semantic.scene import BASE, Scene, astar, oracle_intent
from semantic.stage_a import bootstrap_diff


SYSTEM = ("You are the onboard executor. Compare exactly two available inspection actions. "
          "Choose the better action using the intent summary, current observation, and expected_gain. "
          "Reply with exactly one letter: A or B.")


def explore_action(scene, agent_id):
    """Rule-only frontier move when there is no safe candidate."""
    a = scene.agents[agent_id]
    blocked = scene.obstacles | scene.true_no_go() | scene.observed_forbidden
    home = astar(a.pos, BASE[agent_id], blocked)
    if home is None:
        return None
    if a.energy <= len(home) + 3:
        return {"coordinate":list(BASE[agent_id]),"target_id":None}
    options = []
    for dr, dc in ((-1,0),(0,-1),(0,1),(1,0)):
        p = (a.pos[0]+dr,a.pos[1]+dc)
        if not (0<=p[0]<16 and 0<=p[1]<16) or p in blocked:
            continue
        back = astar(p, BASE[agent_id], blocked)
        if back is None or a.energy < len(back)+3:
            continue
        unseen = sum((r,c) not in scene.seen for r in range(max(0,p[0]-1),min(16,p[0]+2))
                     for c in range(max(0,p[1]-1),min(16,p[1]+2)))
        options.append((unseen,p))
    if not options:
        return None
    unseen, goal = max(options,key=lambda x:(x[0],tuple(-v for v in x[1])))
    return {"coordinate":list(goal),"target_id":None} if unseen > 0 else None


def available_candidates(scene, agent_id, intent, reserved):
    """Safety filter before display; hidden true no-go is used only here, not in the prompt."""
    a = scene.agents[agent_id]
    blocked = scene.obstacles | scene.true_no_go() | scene.observed_forbidden
    result = []
    for c in scene.candidates(agent_id, intent, reserved):
        if c["expected_gain"] < 0 or c["path_steps"] >= 999:
            continue
        goal = tuple(c["coordinate"])
        outward = astar(a.pos, goal, blocked)
        home = astar(goal, BASE[agent_id], blocked)
        if outward is None or home is None:
            continue
        if a.energy < len(outward) + scene.inspection_steps + len(home) + 2:
            continue
        result.append(c)
    return sorted(result, key=lambda c: (-c["expected_gain"], c["target_id"]))


def true_pair_gain(scene, agent_id, candidate, intent):
    """Privileged diagnostic score from hidden target cell; never sent to executor."""
    a = scene.agents[agent_id]
    blocked = scene.obstacles | scene.true_no_go()
    target = candidate["target_id"]
    route = astar(a.pos, scene._truth[target], blocked)
    if route is None:
        return -1
    t = next(t for t in intent["targets"] if t["id"] == target)
    factor = 1 if scene.step + len(route) + scene.inspection_steps <= t["deadline_step"] else .25
    return t["weight"] * factor / (len(route) + scene.inspection_steps)


def oracle_top2_choice(scene, agent_id, pair, intent):
    return max(pair, key=lambda c: (true_pair_gain(scene, agent_id, c, intent), c["expected_gain"]))


def prompt(scene, agent_id, intent, pair):
    a = scene.agents[agent_id]
    summary = {"step": scene.step, "valid_until_step": intent["valid_until_step"],
               "no_go_regions": intent["no_go_regions"],
               "targets": [{"id": t["id"], "description": t["description"], "weight": t["weight"],
                            "deadline_step": t["deadline_step"]} for t in intent["targets"]]}
    nearby = lambda p: abs(p[0]-a.pos[0]) <= 2 and abs(p[1]-a.pos[1]) <= 2
    local = {"position": a.pos, "energy": a.energy,
             "nearby_obstacles": [p for p in sorted(scene.obstacles) if nearby(p)],
             "known_targets": {k: v for k, v in scene.discovered.items() if nearby(v)},
             "completed": sorted(scene.completed)}
    options = [{"number": letter, "coordinate": c["coordinate"], "description": next(
        t["description"] for t in intent["targets"] if t["id"] == c["target_id"]),
        "target_id": c["target_id"], "expected_gain": c["expected_gain"]}
        for letter, c in zip("AB", pair)]
    return json.dumps({"intent_summary": summary, "local_map": local, "candidates": options},
                      ensure_ascii=False, separators=(",", ":"))


def run_episode(seed, policy, model=None, log=None, diagnostics=None, call_records=None):
    scene = Scene(seed, 12)
    cache = {}
    active = [None, None, None]
    calls = invalid = regret = 0
    for tick in range(60):
        intent = oracle_intent(tick >= 20)
        if tick == 20:
            active = [None, None, None]
        reserved = set()
        actions = []
        for agent_id in range(3):
            candidates = available_candidates(scene, agent_id, intent, reserved)
            if not candidates:
                active[agent_id] = None
                actions.append(explore_action(scene,agent_id))
                continue
            committed = next((c for c in candidates if c["target_id"] == active[agent_id]), None)
            if committed is not None:
                chosen = committed
            elif len(candidates) == 1:
                chosen = candidates[0]
            elif policy == "rule_top1":
                chosen = candidates[0]
            elif policy == "rule_top2_oracle":
                chosen = oracle_top2_choice(scene, agent_id, candidates[:2], intent)
            else:
                pair = candidates[:2]
                key = (agent_id, tuple(c["target_id"] for c in pair), tick >= 20)
                prior = cache.get(key)
                if prior is not None and prior in (c["target_id"] for c in pair):
                    chosen = next(c for c in pair if c["target_id"] == prior)
                else:
                    shuffled = list(pair)
                    random.Random(seed*100000 + tick*10 + agent_id).shuffle(shuffled)
                    user = prompt(scene, agent_id, intent, shuffled)
                    result = model.choose_ab(SYSTEM, user)
                    letter = result["parsed"]
                    calls += 1
                    valid = letter in ("A", "B")
                    invalid += not valid
                    chosen = shuffled["AB".index(letter)] if valid else pair[0]
                    cache[key] = chosen["target_id"]
                    privileged = oracle_top2_choice(scene, agent_id, pair, intent)
                    regret += max(0, true_pair_gain(scene, agent_id, privileged, intent) - true_pair_gain(scene, agent_id, chosen, intent))
                    if log is not None:
                        log.write(json.dumps({"stage": "B2", "seed": seed, "step": tick, "agent": agent_id,
                                              "model": model.location, "mapping": {letter: c["target_id"] for letter,c in zip("AB",shuffled)},
                                              "valid_choice": valid, **result}, ensure_ascii=False)+"\n")
                        log.flush()
                    if diagnostics is not None:
                        diagnostics.append({"seed": seed, "step": tick, "agent": agent_id,
                                            "top1_gain": pair[0]["expected_gain"], "top2_gain": pair[1]["expected_gain"],
                                            "gain_gap": pair[0]["expected_gain"]-pair[1]["expected_gain"],
                                            "selected": chosen["target_id"], "top1": pair[0]["target_id"],
                                            "oracle_top2": oracle_top2_choice(scene, agent_id, pair, intent)["target_id"],
                                            "ab_order": "|".join(c["target_id"] for c in shuffled),
                                            "latency_s": result["latency_s"]})
                    if call_records is not None:
                        call_records.append(result)
            active[agent_id] = chosen["target_id"]
            reserved.add(chosen["target_id"])
            actions.append(chosen)
        scene.advance(actions, intent)
    return {"seed": seed, "condition": policy, **scene.metrics(), "model_calls": calls,
            "invalid_output": invalid, "oracle_pair_gain_regret_sum": regret}


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/Qwen2.5-1.5B-Instruct")
    p.add_argument("--label", default="1.5B")
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--seed", type=int, default=7000)
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--output", default="results/semantic/stage_b2")
    args = p.parse_args()
    start = time.perf_counter()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    model = Model(args.model, args.device)
    diagnostics, rows, call_records = [], [], []
    with Path("logs/raw.jsonl").open("a") as log:
        for seed in range(args.seed,args.seed+args.count):
            for condition in ("rule_top1", "rule_top2_oracle", "slm_top2"):
                rows.append(run_episode(seed, condition, model if condition == "slm_top2" else None,
                                        log if condition == "slm_top2" else None,
                                        diagnostics if condition == "slm_top2" else None,
                                        call_records if condition == "slm_top2" else None))
            write_csv(out/"episodes.csv", rows)
            print(seed, *(f"{r['condition']}={r['weighted_completion']:.3f}" for r in rows[-3:]),flush=True)
    write_csv(out/"decisions.csv", diagnostics)
    by = {c: {r["seed"]:r for r in rows if r["condition"]==c} for c in ("rule_top1","rule_top2_oracle","slm_top2")}
    seeds = range(args.seed,args.seed+args.count)
    scores = {c:[by[c][s]["weighted_completion"] for s in seeds] for c in by}
    calls = sum(by["slm_top2"][s]["model_calls"] for s in seeds)
    invalid = sum(by["slm_top2"][s]["invalid_output"] for s in seeds)
    gaps = [r["gain_gap"] for r in diagnostics]
    headrooms = [{"seed":s,"top1":scores["rule_top1"][i],"top2_oracle":scores["rule_top2_oracle"][i],
                  "headroom":scores["rule_top2_oracle"][i]-scores["rule_top1"][i]} for i,s in enumerate(seeds)]
    write_csv(out/"headroom.csv",headrooms)
    def ci(values):
        rng=random.Random(20261214)
        draws=sorted(statistics.mean(rng.choices(values,k=len(values))) for _ in range(1000))
        return [statistics.mean(values),draws[24],draws[974]]
    latencies=sorted(x["latency_s"] for x in call_records)
    summary = {"model": args.model, "label":args.label,"count":args.count,"device":args.device,
               "means":{c:statistics.mean(x) for c,x in scores.items()},
               "mean_ci95":{c:ci(x) for c,x in scores.items()},
               "slm_minus_top1_ci95":bootstrap_diff(scores["slm_top2"],scores["rule_top1"]),
               "oracle_minus_top1_ci95":bootstrap_diff(scores["rule_top2_oracle"],scores["rule_top1"]),
               "headroom_mean":statistics.mean(a-b for a,b in zip(scores["rule_top2_oracle"],scores["rule_top1"])),
               "headroom_over_0_1_fraction":statistics.mean((a-b)>.1 for a,b in zip(scores["rule_top2_oracle"],scores["rule_top1"])),
               "decision_gain_gap_mean":statistics.mean(gaps) if gaps else None,
               "model_calls":calls,"invalid_count":invalid,"invalid_rate":invalid/calls if calls else 0,
               "strict_seed_win_rate":statistics.mean(a>b for a,b in zip(scores["slm_top2"],scores["rule_top1"])),
               "seed_tie_rate":statistics.mean(a==b for a,b in zip(scores["slm_top2"],scores["rule_top1"])),
               "mean_regret_to_top2_oracle_gain":sum(r["oracle_pair_gain_regret_sum"] for r in rows if r["condition"]=="slm_top2")/calls if calls else 0,
               "input_tokens":sum(x["input_tokens"] for x in call_records),
               "output_tokens":sum(x["output_tokens"] for x in call_records),
               "latency_p50_s":statistics.median(latencies) if latencies else None,
               "latency_p95_s":latencies[int(.95*(len(latencies)-1))] if latencies else None,
               "gate_pass": invalid/calls<.01 and statistics.mean(scores["slm_top2"])>=statistics.mean(scores["rule_top1"])-.02,
               "wall_seconds":time.perf_counter()-start,"model_load_s":model.load_seconds}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__": main()
