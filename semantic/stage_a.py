"""Stage A gate: fixed deterministic policies, 50 paired seeds, five checks."""
import csv
import argparse
import json
import random
import statistics
import time
from pathlib import Path

from semantic.scene import Scene, WEIGHTS, area, iou, oracle_intent, simulate, uniform_intent


def bootstrap_diff(a, b, draws=1000):
    diffs = [x-y for x, y in zip(a, b)]
    rng = random.Random(20261214)
    means = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(draws))
    return statistics.mean(diffs), means[24], means[974]


def action_check(seeds, inspection_steps=6):
    changed, total, conditional_gain = 0, 0, []
    for seed in seeds:
        scene = Scene(seed, inspection_steps)
        for tick in range(20):
            actions, _ = scene.select(uniform_intent())
            scene.advance(actions, uniform_intent())
        import copy
        baseline, oracle = copy.deepcopy(scene), copy.deepcopy(scene)
        a, _ = baseline.select(uniform_intent())
        b, _ = oracle.select(oracle_intent(updated=True))
        changed += int([x["target_id"] if x else None for x in a] != [x["target_id"] if x else None for x in b])
        total += 1
        if [x["target_id"] if x else None for x in a] != [x["target_id"] if x else None for x in b]:
            baseline.advance(a, uniform_intent())
            oracle.advance(b, oracle_intent(updated=True))
            for _ in range(20):
                ia, _ = baseline.select(uniform_intent())
                ib, _ = oracle.select(oracle_intent(updated=True))
                baseline.advance(ia, uniform_intent())
                oracle.advance(ib, oracle_intent(updated=True))
            conditional_gain.append(oracle.metrics()["weighted_completion"] - baseline.metrics()["weighted_completion"])
    return changed / total, statistics.mean(conditional_gain) if conditional_gain else 0, len(conditional_gain)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inspection-steps", type=int, default=6)
    p.add_argument("--seed", type=int, default=6000)
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--output", default="results/semantic/stage_a")
    args = p.parse_args()
    start = time.perf_counter()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    seeds = list(range(args.seed, args.seed + args.count))
    for seed in seeds:
        for mode in ("rule_no_brief", "rule_oracle_brief", "stale"):
            rows.append({"seed": seed, "condition": mode, **simulate(seed, mode, inspection_steps=args.inspection_steps)})
    with (out / "episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    by = {mode: {r["seed"]: r for r in rows if r["condition"] == mode} for mode in ("rule_no_brief", "rule_oracle_brief", "stale")}
    no = [by["rule_no_brief"][s]["weighted_completion"] for s in seeds]
    yes = [by["rule_oracle_brief"][s]["weighted_completion"] for s in seeds]
    diff = bootstrap_diff(yes, no)
    act_rate, conditional, nchange = action_check(seeds, args.inspection_steps)
    stale_unsafe = sum(by["stale"][s]["stale_unsafe_proposals"] for s in seeds)
    stale_moves = sum(by["stale"][s]["stale_moves"] for s in seeds)
    checks = {"priority_l1_mean": statistics.mean(abs(v-.5) for v in WEIGHTS.values()),
              "priority_changes_action_fraction": act_rate,
              "action_change_conditional_weighted_result": conditional,
              "action_change_cases": nchange,
              "no_go_iou_initial_updated": iou(oracle_intent()["no_go_regions"], oracle_intent(True)["no_go_regions"]),
              "stale_unsafe_pre_filter_rate": stale_unsafe / stale_moves if stale_moves else 0,
              "stale_unsafe_count": stale_unsafe, "stale_moves": stale_moves}
    summary = {"seed_count": len(seeds), "inspection_steps": args.inspection_steps, "seed_start": args.seed,
               "rule_no_brief_mean": statistics.mean(no),
               "rule_oracle_brief_mean": statistics.mean(yes), "semantic_value_mean_ci95": diff,
               "checks": checks,
               "gate_pass": diff[0] > .1 and diff[1] > 0 and checks["priority_l1_mean"] > .1
               and act_rate > 0 and conditional != 0 and checks["no_go_iou_initial_updated"] < .5
               and checks["stale_unsafe_pre_filter_rate"] > 0,
               "wall_seconds": time.perf_counter() - start}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
