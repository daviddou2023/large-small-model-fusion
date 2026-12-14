"""Minimal, reproducible UAV task allocation and model comparison prototype."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

SIZE = 8
MOVES = ((0, 1), (1, 0), (0, -1), (-1, 0))


def distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def neighbors(p, blocked):
    for dx, dy in MOVES:
        q = (p[0] + dx, p[1] + dy)
        if 0 <= q[0] < SIZE and 0 <= q[1] < SIZE and q not in blocked:
            yield q


def path(start, goal, blocked):
    if goal in blocked:
        return []
    queue = [start]
    parent = {start: None}
    for cur in queue:
        if cur == goal:
            break
        for nxt in neighbors(cur, blocked):
            if nxt not in parent:
                parent[nxt] = cur
                queue.append(nxt)
    if goal not in parent:
        return []
    out = []
    cur = goal
    while cur != start:
        out.append(cur)
        cur = parent[cur]
    return out[::-1]


@dataclass
class World:
    seed: int
    step: int = 0
    pos: list = field(default_factory=lambda: [[0, 0], [7, 0], [0, 7]])
    energy: list = field(default_factory=lambda: [22, 22, 22])
    blocked: set = field(default_factory=set)
    targets: dict = field(default_factory=dict)
    seen: set = field(default_factory=set)
    found: set = field(default_factory=set)
    done: set = field(default_factory=set)
    data_pending: int = 0
    data_delivered: int = 0
    violations: int = 0
    interventions: int = 0
    proposal_invalid: int = 0
    discovery_times: list = field(default_factory=list)

    @classmethod
    def make(cls, seed):
        rng = random.Random(seed)
        start = {(0, 0), (7, 0), (0, 7), (7, 7)}
        blocked = set(rng.sample([p for p in ((x, y) for x in range(SIZE) for y in range(SIZE)) if p not in start], 7))
        possible = [p for p in ((x, y) for x in range(SIZE) for y in range(SIZE)) if p not in blocked and p not in start]
        cells = rng.sample(possible, 4)
        targets = {str(i): {"cell": list(c), "priority": 2 if i == 0 else 1, "deadline": 10 + i * 4} for i, c in enumerate(cells)}
        w = cls(seed=seed, blocked=blocked, targets=targets)
        w.observe()
        return w

    def observe(self):
        for x, y in self.pos:
            for a in range(max(0, x - 1), min(SIZE, x + 2)):
                for b in range(max(0, y - 1), min(SIZE, y + 2)):
                    self.seen.add((a, b))
        for tid, t in self.targets.items():
            if tuple(t["cell"]) in self.seen and tid not in self.found:
                self.found.add(tid)
                self.discovery_times.append(self.step)

    def view(self):
        # No hidden target or unseen obstacle can enter a model prompt.
        known_targets = [{"id": k, **v} for k, v in self.targets.items() if k in self.found and k not in self.done]
        frontier = [list(p) for p in sorted(self.seen) if any(q not in self.seen for q in neighbors(p, set()))]
        return {"step": self.step, "size": SIZE, "agents": [{"id": i, "cell": p, "energy": e} for i, (p, e) in enumerate(zip(self.pos, self.energy))],
                "known_blocked": [list(p) for p in sorted(self.blocked & self.seen)], "known_targets": known_targets,
                "frontier": frontier[:24], "coverage": round(len(self.seen) / (SIZE * SIZE), 3),
                "data_pending": self.data_pending}

    def candidates(self):
        v = self.view()
        return [t["cell"] for t in v["known_targets"]] + v["frontier"]

    def rule(self):
        v = self.view()
        blocked = set(map(tuple, v["known_blocked"]))
        options = []
        for agent in v["agents"]:
            if agent["energy"] < 2:
                continue
            for t in v["known_targets"]:
                route = path(tuple(agent["cell"]), tuple(t["cell"]), blocked)
                if route:
                    value = 6 * t["priority"] - len(route) - max(0, self.step + len(route) - t["deadline"]) * 3
                    options.append((value, -agent["id"], agent["id"], t["cell"]))
            for cell in v["frontier"]:
                route = path(tuple(agent["cell"]), tuple(cell), blocked)
                if route:
                    novelty = sum(q not in self.seen for q in neighbors(tuple(cell), set()))
                    options.append((2 * novelty - len(route), -agent["id"], agent["id"], cell))
        if not options:
            return {"agent": 0, "goal": self.pos[0]}
        best = max(options)
        return {"agent": best[2], "goal": best[3]}

    def apply(self, proposal):
        fallback = self.rule()
        valid = isinstance(proposal, dict) and isinstance(proposal.get("agent"), int) and 0 <= proposal["agent"] < 3
        goal = proposal.get("goal") if valid else None
        valid = valid and isinstance(goal, list) and len(goal) == 2 and all(isinstance(x, int) and 0 <= x < SIZE for x in goal)
        valid = valid and goal in self.candidates()
        if not valid:
            self.proposal_invalid += 1
            self.interventions += 1
            proposal = fallback
        i, goal = proposal["agent"], proposal["goal"]
        known = set(map(tuple, self.view()["known_blocked"]))
        route = path(tuple(self.pos[i]), tuple(goal), known)
        if not route or self.energy[i] < 1:
            self.interventions += 1
            proposal = fallback
            i, goal = proposal["agent"], proposal["goal"]
            route = path(tuple(self.pos[i]), tuple(goal), known)
        nxt = route[0] if route else tuple(self.pos[i])
        # Common final shield; newly discovered obstacles block movement.
        if nxt in self.blocked or nxt in (tuple(p) for j, p in enumerate(self.pos) if j != i):
            self.interventions += 1
            nxt = tuple(self.pos[i])
        if nxt != tuple(self.pos[i]):
            self.pos[i] = list(nxt)
            self.energy[i] -= 1
        self.step += 1
        self.observe()
        for tid, t in self.targets.items():
            if tid in self.found and tid not in self.done and t["cell"] == self.pos[i]:
                self.done.add(tid)
                self.data_pending += 1
        # Explicit link abstraction, deterministic for a given seed and step.
        phase = (self.step // 5) % 3
        bits = [384, 128, 64][phase]
        loss = [0.05, 0.2, 0.4][phase]
        rng = random.Random(self.seed * 10000 + self.step)
        if self.data_pending and bits >= 128 and rng.random() >= loss:
            self.data_pending -= 1
            self.data_delivered += 1
        return {"phase": phase, "bits_capacity": bits, "loss": loss}

    def metrics(self):
        return {"completed": len(self.done), "found": len(self.found), "coverage": len(self.seen) / 64,
                "mean_discovery_step": statistics.mean(self.discovery_times) if self.discovery_times else None,
                "data_delivered": self.data_delivered, "violations": self.violations,
                "interventions": self.interventions, "invalid_proposals": self.proposal_invalid}


def parse_answer(raw):
    try:
        m = re.search(r"\{[^{}]*\}", raw, re.S)
        obj = json.loads(m.group(0)) if m else None
        return obj if isinstance(obj, dict) else None
    except (ValueError, AttributeError):
        return None


class LocalModel:
    def __init__(self, location, prompt_version="v1"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.location = location
        self.prompt_version = prompt_version
        t = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(location, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(location, torch_dtype=torch.float16, device_map="cuda", local_files_only=True)
        self.load_s = time.perf_counter() - t
        self.peak_mb = torch.cuda.max_memory_allocated() / 2**20

    def infer(self, view):
        candidates = [t["cell"] for t in view["known_targets"]] + view["frontier"]
        if self.prompt_version == "v2":
            prompt = ("Select an agent id 0, 1, or 2 and a goal EXACTLY from the candidate list. "
                      "Prioritize known urgent targets; otherwise explore. Do not invent a cell. "
                      "Output JSON only with EXACT keys agent and goal, never agent_id. "
                      "Example format: {\"agent\":0,\"goal\":[0,1]}. "
                      "Candidates: " + json.dumps(candidates, separators=(",", ":")) + "\nState: "
                      + json.dumps(view, ensure_ascii=False, separators=(",", ":")))
        else:
            prompt = ("Choose ONE agent and ONE goal from known_targets cells or frontier cells. "
                      "Prefer urgent high priority targets and exploration. Never infer hidden target locations. "
                      "Return only JSON like {\"agent\":0,\"goal\":[2,3]}.\nState: " + json.dumps(view, ensure_ascii=False, separators=(",", ":")))
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        x = self.tokenizer(text, return_tensors="pt").to("cuda")
        self.torch.cuda.synchronize()
        start = time.perf_counter()
        with self.torch.inference_mode():
            y = self.model.generate(**x, max_new_tokens=64 if self.prompt_version == "v2" else 48, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
        self.torch.cuda.synchronize()
        sec = time.perf_counter() - start
        raw = self.tokenizer.decode(y[0][x.input_ids.shape[-1]:], skip_special_tokens=True)
        return {"proposal": parse_answer(raw), "raw": raw, "in_tokens": int(x.input_ids.shape[-1]), "out_tokens": int(y.shape[-1] - x.input_ids.shape[-1]), "infer_s": sec}


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def first_states(count, seed0=1000):
    states = []
    for seed in range(seed0, seed0 + count):
        w = World.make(seed)
        for _ in range(seed % 5):
            w.apply(w.rule())
        states.append(w)
    return states


def score_one(world, proposal):
    import copy
    w = copy.deepcopy(world)
    w.apply(proposal)
    for _ in range(3):
        w.apply(w.rule())
    m = w.metrics()
    return m["completed"], m["coverage"], m["data_delivered"], w.proposal_invalid


def run_model(args):
    model = LocalModel(args.model_path, args.prompt_version)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    model.infer(World.make(999).view())  # warmup, not part of timing
    meta = {"model": args.model_path, "load_s": model.load_s, "peak_mb": model.peak_mb,
            "precision": "fp16", "quantization": "none", "warmup": 1, "prompt_version": args.prompt_version,
            "torch": model.torch.__version__, "cuda": model.torch.version.cuda}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    rows = []
    for n, w in enumerate(first_states(args.count, args.seed)):
        view = w.view()
        result = model.infer(view)
        rule = w.rule()
        a = score_one(w, result["proposal"])
        b = score_one(w, rule)
        rows.append({"seed": w.seed, "step": w.step, "input": json.dumps(view, separators=(",", ":")),
                     "proposal": json.dumps(result["proposal"]), "raw": result["raw"],
                     "rule": json.dumps(rule), "completed": a[0], "coverage": a[1], "data_delivered": a[2],
                     "invalid": a[3], "rule_completed": b[0], "rule_coverage": b[1], "rule_data_delivered": b[2],
                     "in_tokens": result["in_tokens"], "out_tokens": result["out_tokens"], "infer_s": result["infer_s"]})
        if (n + 1) % 10 == 0:
            save_rows(out / "paired.csv", rows)
            print(f"{n+1}/{args.count} mean inference {statistics.mean(float(r['infer_s']) for r in rows):.2f}s", flush=True)
    save_rows(out / "paired.csv", rows)


def analyze(args):
    def read(p):
        with open(p, newline="") as f:
            return list(csv.DictReader(f))
    small, large = read(Path(args.small) / "paired.csv"), read(Path(args.large) / "paired.csv")
    assert [r["seed"] for r in small] == [r["seed"] for r in large]
    groups = {"both_good": 0, "small_only": 0, "large_only": 0, "both_poor": 0}
    details = []
    for s, l in zip(small, large):
        # Objective short rollout: complete a target, then coverage.
        sv = (int(s["completed"]), float(s["coverage"]))
        lv = (int(l["completed"]), float(l["coverage"]))
        rv = (int(s["rule_completed"]), float(s["rule_coverage"]))
        sg, lg = sv >= rv, lv >= rv
        name = "both_good" if sg and lg else "small_only" if sg else "large_only" if lg else "both_poor"
        groups[name] += 1
        details.append({"seed": s["seed"], "group": name, "small": sv, "large": lv, "rule": rv,
                        "small_proposal": s["proposal"], "large_proposal": l["proposal"]})
    Path(args.output).mkdir(parents=True, exist_ok=True)
    Path(args.output, "diagnosis.json").write_text(json.dumps({"groups": groups, "cases": details}, indent=2, ensure_ascii=False))
    print(groups)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("model")
    r.add_argument("--model-path", required=True)
    r.add_argument("--output", required=True)
    r.add_argument("--count", type=int, default=10)
    r.add_argument("--seed", type=int, default=1000)
    r.add_argument("--prompt-version", choices=["v1", "v2"], default="v1")
    a = sub.add_parser("analyze")
    a.add_argument("--small", required=True)
    a.add_argument("--large", required=True)
    a.add_argument("--output", required=True)
    args = p.parse_args()
    {"model": run_model, "analyze": analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
