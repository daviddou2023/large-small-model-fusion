"""Read-only post-hoc diagnosis of the frozen stage B run; no model calls."""
from __future__ import annotations

import ast
import csv
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    start = time.perf_counter()
    out = Path("results/semantic/diagnosis_b1")
    out.mkdir(parents=True, exist_ok=True)
    episodes = {int(r["seed"]): r for r in csv.DictReader(open("results/semantic/stage_b/episodes.csv"))}
    calls = [json.loads(line) for line in open("logs/raw.jsonl")]
    calls = [r for r in calls if r.get("stage") == "B" and r.get("model") == "models/Qwen2.5-1.5B-Instruct"
             and r.get("seed") in episodes]
    calls.sort(key=lambda r: (r["seed"], r["step"], r["agent"]))
    assert len(calls) == 559, f"expected frozen run, found {len(calls)}"
    detail = []
    previous = {}
    for r in calls:
        options = json.loads(r["input"][1]["content"])["candidate_actions"]
        choice = r["parsed"].get("choice") if isinstance(r["parsed"], dict) else None
        chosen = options[choice] if type(choice) is int and 0 <= choice < len(options) else None
        available = [c for c in options if c["available"] and c["expected_gain"] >= 0]
        best = max(c["expected_gain"] for c in available)
        valid = bool(r["valid_choice"])
        seed = r["seed"]
        completed = ast.literal_eval(episodes[seed]["completed_steps"])
        target_completed_later = (chosen is not None and chosen["target_id"] in completed
                                  and completed[chosen["target_id"]] > r["step"])
        detail.append({"seed": seed, "step": r["step"], "agent": r["agent"],
                       "choice": choice, "valid": int(valid), "available_count": len(available),
                       "best_gain": best, "selected_gain": chosen["expected_gain"] if chosen else "",
                       "regret_if_valid": round(best-chosen["expected_gain"], 6) if valid else "",
                       "invalid_reason": "unavailable" if chosen and not valid else ("parse_or_range" if not valid else ""),
                       "same_as_previous_call_in_seed": int(choice == previous[seed]) if seed in previous else "",
                       "input_tokens": r["input_tokens"],
                       "episode_completion": float(episodes[seed]["weighted_completion"]),
                       "selected_target_completed_later": int(target_completed_later)})
        previous[seed] = choice
    write_csv(out / "calls.csv", detail)
    pos = []
    for i in range(5):
        subset = [r for r in detail if r["choice"] == i]
        pos.append({"position": i, "selected_count": len(subset), "invalid_count": sum(1-r["valid"] for r in subset),
                    "invalid_rate_given_selected": sum(1-r["valid"] for r in subset)/len(subset) if subset else 0})
    write_csv(out / "01_invalid_by_position.csv", pos)
    repeat = [r for r in detail if r["same_as_previous_call_in_seed"] != ""]
    repeat_rows = [{"scope": "consecutive_calls_within_seed", "pairs": len(repeat),
                    "same_index_count": sum(r["same_as_previous_call_in_seed"] for r in repeat),
                    "same_index_rate": statistics.mean(r["same_as_previous_call_in_seed"] for r in repeat)}]
    write_csv(out / "02_index_repeat.csv", repeat_rows)
    valid = [r for r in detail if r["valid"]]
    regret_rows = [{"group": "valid", "calls": len(valid),
                    "mean_regret": statistics.mean(r["regret_if_valid"] for r in valid),
                    "median_regret": statistics.median(r["regret_if_valid"] for r in valid)},
                   {"group": "invalid", "calls": len(detail)-len(valid), "mean_regret": "", "median_regret": ""}]
    write_csv(out / "03_regret.csv", regret_rows)
    conditional = []
    for label, subset in (("valid", valid), ("invalid", [r for r in detail if not r["valid"]])):
        conditional.append({"group": label, "calls": len(subset),
                            "mean_episode_completion_given_call": statistics.mean(r["episode_completion"] for r in subset),
                            "selected_target_completed_later_rate": statistics.mean(r["selected_target_completed_later"] for r in subset),
                            "interpretation": "descriptive; calls within an episode are dependent and fallback can alter completion"})
    write_csv(out / "04_conditional_completion.csv", conditional)
    tokens = [r["input_tokens"] for r in detail]
    cuts = [sorted(tokens)[int(q*(len(tokens)-1))] for q in (.25,.5,.75)]
    bins = defaultdict(list)
    for r in detail:
        index = sum(r["input_tokens"] > cut for cut in cuts)
        bins[index].append(r)
    token_rows = [{"bin": i+1, "min_tokens": min(r["input_tokens"] for r in bins[i]),
                   "max_tokens": max(r["input_tokens"] for r in bins[i]), "calls": len(bins[i]),
                   "mean_input_tokens": statistics.mean(r["input_tokens"] for r in bins[i]),
                   "invalid_rate": statistics.mean(1-r["valid"] for r in bins[i])} for i in range(4)]
    write_csv(out / "05_tokens_vs_invalid.csv", token_rows)
    counts = Counter(r["available_count"] for r in detail)
    write_csv(out / "06_available_count.csv", [{"available_count": i, "calls": counts[i],
               "fraction": counts[i]/len(detail)} for i in range(1,6)])
    summary = {"source_logs": "logs/raw.jsonl, stage B seeds 7000-7049", "calls": len(detail),
               "invalid": len(detail)-len(valid), "invalid_rate": 1-len(valid)/len(detail),
               "same_index_rate": repeat_rows[0]["same_index_rate"], "chosen_positions": dict(Counter(r["choice"] for r in detail)),
               "valid_mean_regret": regret_rows[0]["mean_regret"],
               "marginal_independent_repeat_rate": sum((sum(r["choice"] == j for r in detail)/len(detail))**2 for j in range(5)),
               "wall_seconds": time.perf_counter()-start}
    (out / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    (out / "B1.md").write_text(
        "# B1 阶段诊断\n\n"
        f"无效选择 {summary['invalid']}/{summary['calls']} = {summary['invalid_rate']:.3f}；"
        f"同一种子连续调用的同索引重复率 {summary['same_index_rate']:.3f}；"
        f"按整体位置频率独立抽取的参考值 {summary['marginal_independent_repeat_rate']:.3f}。"
        f"各位置选择次数 {summary['chosen_positions']}。\n\n"
        "所有无效记录均为 schema 合法、编号范围内但候选不可用。五候选接口把已占用、已完成目标继续显示给模型，"
        "这制造了无效动作机会；合法性校验本身正常。位置 0 从未被选中，位置 2 占多数无效选择，"
        "说明位置偏好参与失误；连续重复率与独立参考值接近，不能称为单一固定编号。"
        "现有日志不能单独识别模型内在能力与接口效应；需 B2 在只给可用候选并打乱位置后检验。\n\n"
        "条件完成率是描述性关联：一次 episode 会产生多次调用，安全回退会改变轨迹。"
        "不能把它解释成一次合法或无效选择的因果效果。详见六个 CSV。\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
