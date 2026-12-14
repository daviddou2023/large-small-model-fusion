"""Stage B: actual 1.5B executor on fifty fixed oracle episodes."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from semantic.models import Model, SLM_SYSTEM, choice_from, slm_user
from semantic.scene import Scene, oracle_intent, simulate
from semantic.stage_a import bootstrap_diff


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/Qwen2.5-1.5B-Instruct")
    p.add_argument("--output", default="results/semantic/stage_b")
    p.add_argument("--seed", type=int, default=7000)
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)
    started = time.perf_counter()
    model = Model(args.model, args.device)
    model.call(SLM_SYSTEM, slm_user(oracle_intent(), Scene(999).local_view(), 0,
               Scene(999).candidates(0, oracle_intent(), set())), 64)
    rows, diagnostics, calls, invalid = [], [], 0, 0
    with Path("logs/raw.jsonl").open("a") as log:
        for seed in range(args.seed, args.seed + args.count):
            scene = Scene(seed, 12)
            cache = {}
            for tick in range(60):
                intent = oracle_intent(tick >= 20)

                def chooser(world, agent_id, current_intent, candidates):
                    nonlocal calls, invalid
                    # Reconsult at a new assignment, task completion, or brief update.
                    key = (agent_id, tick >= 20)
                    cached_target = cache.get(key)
                    if cached_target is not None:
                        cached_index = next((j for j, c in enumerate(candidates)
                                             if c["target_id"] == cached_target and c["expected_gain"] >= 0), None)
                        if cached_index is not None:
                            return cached_index
                    user = slm_user(current_intent, world.local_view(), agent_id, candidates)
                    result = model.call(SLM_SYSTEM, user, 64)
                    choice = choice_from(result)
                    calls += 1
                    valid = choice is not None and candidates[choice]["expected_gain"] >= 0
                    invalid += int(not valid)
                    log.write(json.dumps({"stage": "B", "seed": seed, "step": tick, "agent": agent_id,
                                          "model": args.model, **result, "valid_choice": valid}, ensure_ascii=False) + "\n")
                    log.flush()
                    if valid:
                        cache[key] = candidates[choice]["target_id"]
                    else:
                        # Hold the safety fallback assignment until its state changes.
                        cache[key] = max(candidates, key=lambda c: c["expected_gain"])["target_id"]
                    if len(diagnostics) < 200:
                        diagnostics.append({"seed": seed, "step": tick, "agent": agent_id,
                                            "choice": choice, "best": max(range(5), key=lambda j: candidates[j]["expected_gain"]),
                                            "confidence": result["parsed"].get("confidence") if isinstance(result["parsed"], dict) else None,
                                            "latency_s": result["latency_s"], "valid": valid})
                    return choice

                actions, _ = scene.select(intent, chooser)
                scene.advance(actions, intent)
            metric = scene.metrics()
            oracle = simulate(seed, "rule_oracle_brief", inspection_steps=12)
            rows.append({"seed": seed, **metric, "oracle_weighted_completion": oracle["weighted_completion"]})
            with (out / "episodes.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
            print(f"{seed}: slm={metric['weighted_completion']:.3f} oracle={oracle['weighted_completion']:.3f} calls={calls} invalid={invalid}", flush=True)
    with (out / "diagnostic_states.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=diagnostics[0].keys()); writer.writeheader(); writer.writerows(diagnostics)
    slm = [r["weighted_completion"] for r in rows]
    oracle = [r["oracle_weighted_completion"] for r in rows]
    diff = bootstrap_diff(slm, oracle)
    summary = {"count": len(rows), "device": args.device, "slm_mean": statistics.mean(slm), "oracle_mean": statistics.mean(oracle),
               "slm_minus_oracle_mean_ci95": diff, "invalid_count": invalid, "slm_calls": calls,
               "invalid_rate": invalid / calls, "gate_pass": invalid / calls < .1 and abs(diff[0]) <= .05,
               "wall_seconds": time.perf_counter() - started, "model_load_s": model.load_seconds,
               "model_peak_mb": model.peak_mb, "decision_cache": "reconsult on completion or brief update; same cached choice between events"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
