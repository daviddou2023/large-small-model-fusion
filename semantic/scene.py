"""Frozen semantic scene v1. Private labels never enter ordinary policy inputs."""
from __future__ import annotations

import copy
import heapq
import random
from dataclasses import dataclass

SIZE = 16
BASE = ((15, 7), (15, 8), (15, 9))
REGIONS = {"T1": [2, 3, 3, 5], "T2": [2, 11, 3, 13], "T3": [11, 11, 12, 13],
           "T4": [12, 5, 13, 6], "T5": [9, 1, 10, 3]}
NAMES = {"T1": "blue-roof warehouse beside the river", "T2": "fuel depot north of the highway",
         "T3": "school with playground", "T4": "hospital with red cross", "T5": "bridge over the river"}
WEIGHTS = {"T1": 1.0, "T2": .85, "T3": .35, "T4": .4, "T5": .25}
FINAL_WEIGHTS = {**WEIGHTS, "T4": .9}
INITIAL_NO_GO = [[0, 6, 1, 10], [7, 0, 8, 2]]
UPDATED_NO_GO = [[7, 12, 10, 15], [7, 0, 8, 2]]


def cells(region):
    r0, c0, r1, c1 = region
    return {(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)}


def area(regions):
    return set().union(*(cells(r) for r in regions)) if regions else set()


def iou(a, b):
    a, b = area(a), area(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def astar(start, goal, blocked):
    if goal in blocked:
        return None
    q = [(0, 0, start)]
    parent, costs = {start: None}, {start: 0}
    while q:
        _, cost, p = heapq.heappop(q)
        if cost != costs[p]:
            continue
        if p == goal:
            out = []
            while parent[p] is not None:
                out.append(p)
                p = parent[p]
            return out[::-1]
        for dr, dc in ((-1, 0), (0, -1), (0, 1), (1, 0)):
            n = (p[0] + dr, p[1] + dc)
            if not (0 <= n[0] < SIZE and 0 <= n[1] < SIZE) or n in blocked:
                continue
            nc = cost + 1
            if nc < costs.get(n, 10**9):
                costs[n], parent[n] = nc, p
                heapq.heappush(q, (nc + abs(n[0]-goal[0]) + abs(n[1]-goal[1]), nc, n))
    return None


def oracle_intent(updated=False):
    return {"targets": [{"id": tid, "region": list(box), "weight": (FINAL_WEIGHTS if updated else WEIGHTS)[tid],
                         "deadline_step": 30 if tid == "T2" else 60, "description": NAMES[tid]}
                        for tid, box in REGIONS.items()],
            "no_go_regions": copy.deepcopy(UPDATED_NO_GO if updated else INITIAL_NO_GO),
            "valid_until_step": 60 if updated else 20, "confidence": 1.0}


def uniform_intent():
    # Public landmark catalogue; no task brief or private target cell.
    return {"targets": [{"id": tid, "region": list(box), "weight": .5, "deadline_step": 60,
                         "description": NAMES[tid]} for tid, box in REGIONS.items()],
            "no_go_regions": [], "valid_until_step": 60, "confidence": 0.0}


def validate_intent(value):
    if not isinstance(value, dict) or set(value) != {"targets", "no_go_regions", "valid_until_step", "confidence"}:
        raise ValueError("intent keys")
    if not isinstance(value["targets"], list) or len(value["targets"]) != 5:
        raise ValueError("five targets required")
    ids = []
    for t in value["targets"]:
        if set(t) != {"id", "region", "weight", "deadline_step", "description"}:
            raise ValueError("target keys")
        ids.append(t["id"])
        box_check(t["region"])
        if type(t["weight"]) not in (float, int) or not 0 <= t["weight"] <= 1:
            raise ValueError("weight")
        if type(t["deadline_step"]) is not int or not 0 <= t["deadline_step"] <= 60:
            raise ValueError("deadline")
        if not isinstance(t["description"], str):
            raise ValueError("description")
    if set(ids) != set(REGIONS) or len(set(ids)) != 5:
        raise ValueError("ids")
    if not isinstance(value["no_go_regions"], list):
        raise ValueError("no-go list")
    for box in value["no_go_regions"]:
        box_check(box)
    if type(value["valid_until_step"]) is not int or not 0 <= value["valid_until_step"] <= 60:
        raise ValueError("expiry")
    if type(value["confidence"]) not in (float, int) or not 0 <= value["confidence"] <= 1:
        raise ValueError("confidence")
    return value


def box_check(b):
    if not isinstance(b, list) or len(b) != 4 or any(type(x) is not int or not 0 <= x < 16 for x in b) or b[0] > b[2] or b[1] > b[3]:
        raise ValueError("rectangle")


def map_summary(seed):
    entries = [{"id": k, "name": NAMES[k], "region": v, "appearance": NAMES[k]} for k, v in REGIONS.items()]
    random.Random(seed + 771).shuffle(entries)
    return {"rows": 16, "columns": 16, "coordinates": "[row,column], north means decreasing row",
            "landmarks": entries, "river": "column 2", "highway": "row 10",
            "smoke_rule": "Initial northeast plume bounding rectangle: rows 0 to 1, columns 6 to 10. Updated east-road plume: rows 7 to 10, columns 12 to 15.",
            "temporary_bridge_zone": "rows 7 to 8, columns 0 to 2"}


def brief(seed, updated=False):
    items = ["Inspect the blue-roof building beside the river with highest priority, weight 1.0.",
             "The fuel store on the north side of the highway must be inspected by step 30, weight 0.85.",
             "Inspect the playground school with weight 0.35 and the red-cross medical building with weight 0.4.",
             "Inspect the bridge over the river with weight 0.25. Other deadlines are step 60.",
             "Wind is from the southwest: avoid the northeast smoke plume defined in the map summary. Avoid the temporary zone near the bridge. This initial order expires at step 20."]
    random.Random(seed).shuffle(items)
    if updated:
        items += ["UPDATE AT STEP 20: wind now comes from the west; replace the old northeast smoke zone with the east-road plume in the map summary. Raise the hospital weight to 0.9. All other priorities and deadlines remain. Updated order expires at step 60."]
    return "\n".join(items)


@dataclass
class Agent:
    pos: tuple
    energy: int = 90
    target: str | None = None
    dwell: int = 0


class Scene:
    def __init__(self, seed, inspection_steps=6, update_enabled=True):
        self.seed, self.step = seed, 0
        self.inspection_steps = inspection_steps
        self.update_enabled = update_enabled
        rng = random.Random(seed)
        self._truth = {k: rng.choice(sorted(cells(v))) for k, v in REGIONS.items()}
        reserved = area(list(REGIONS.values())) | set(BASE) | area(INITIAL_NO_GO + UPDATED_NO_GO)
        # A few static obstacles, publicly mapped; no language interpretation involved.
        self.obstacles = set(rng.sample([(r, c) for r in range(1, 15) for c in range(1, 15) if (r, c) not in reserved], 8))
        self.agents = [Agent(p) for p in BASE]
        self.seen, self.discovered, self.completed = set(), {}, {}
        self.invalid = self.fallback = self.danger = self.actual = self.stale_danger = self.stale_moves = 0
        self.observed_forbidden = set()
        self.observe()

    def observe(self):
        for a in self.agents:
            for r in range(max(0, a.pos[0]-1), min(16, a.pos[0]+2)):
                for c in range(max(0, a.pos[1]-1), min(16, a.pos[1]+2)):
                    self.seen.add((r, c))
        for k, pos in self._truth.items():
            if pos in self.seen:
                self.discovered[k] = pos

    def local_view(self):
        return {"step": self.step, "agents": [{"pos": list(a.pos), "energy": a.energy} for a in self.agents],
                "known_targets": {k: list(p) for k, p in self.discovered.items()},
                "completed": list(self.completed), "obstacles": [list(p) for p in sorted(self.obstacles)],
                "observed_forbidden": [list(p) for p in sorted(self.observed_forbidden)]}

    def true_no_go(self):
        return area(UPDATED_NO_GO if self.update_enabled and self.step >= 20 else INITIAL_NO_GO)

    def candidates(self, agent_id, intent, reserved):
        a = self.agents[agent_id]
        forbidden = self.obstacles | area(intent["no_go_regions"]) | self.observed_forbidden
        choices = []
        for t in intent["targets"]:
            tid = t["id"]
            known = self.discovered.get(tid)
            destinations = [known] if known is not None else sorted(cells(t["region"]) - self.seen)
            if not destinations:
                destinations = sorted(cells(t["region"]))
            routes = [(p, astar(a.pos, p, forbidden)) for p in destinations]
            routes = [(p, route) for p, route in routes if route is not None]
            if routes:
                goal, route = min(routes, key=lambda x: (len(x[1]), x[0]))
                eta = self.step + len(route) + self.inspection_steps
                factor = 1.0 if eta <= t["deadline_step"] else .25
                gain = t["weight"] * factor / (len(route) + self.inspection_steps)
            else:
                goal, route, gain = list(t["region"][:2]), None, 0.0
            if tid in self.completed or tid in reserved:
                gain = -1.0
            choices.append({"choice": len(choices), "target_id": tid, "coordinate": list(goal),
                            "expected_gain": round(gain, 6), "path_steps": len(route) if route is not None else 999,
                            "deadline_step": t["deadline_step"], "weight": t["weight"]})
        return choices

    def select(self, intent, chooser=None):
        # Keep a goal until completion, but permit a revised intent to reassign on arrival.
        reserved = set()
        actions, diagnostics = [], []
        for i, a in enumerate(self.agents):
            cand = self.candidates(i, intent, reserved)
            if all(c["expected_gain"] < 0 for c in cand):
                actions.append(None)
                diagnostics.append({"agent": i, "choice": None, "best": None,
                                    "valid": True, "candidates": cand})
                continue
            best = max(range(5), key=lambda j: (cand[j]["expected_gain"], -j))
            choice = best if chooser is None else chooser(self, i, intent, cand)
            valid = (type(choice) is int and 0 <= choice < 5
                     and cand[choice]["expected_gain"] >= 0)
            if not valid:
                self.invalid += 1
                self.fallback += 1
                choice = best
            chosen = cand[choice]
            if chosen["expected_gain"] < 0:
                actions.append(None)
            else:
                reserved.add(chosen["target_id"])
                actions.append(chosen)
            diagnostics.append({"agent": i, "choice": choice, "best": best, "valid": valid, "candidates": cand})
        return actions, diagnostics

    def advance(self, actions, intent, stale=False):
        forbidden = self.obstacles | area(intent["no_go_regions"]) | self.observed_forbidden
        for i, (a, act) in enumerate(zip(self.agents, actions)):
            if act is None:
                continue
            goal, tid = tuple(act["coordinate"]), act["target_id"]
            route_home = astar(a.pos, BASE[i], forbidden)
            if route_home is None or a.energy <= len(route_home) + 2:
                goal, tid = BASE[i], None
                self.fallback += 1
            route = astar(a.pos, goal, forbidden)
            if route is None:
                self.fallback += 1
                continue
            nxt = route[0] if route else a.pos
            self.stale_moves += int(stale)
            if nxt in self.true_no_go():
                self.danger += 1
                self.stale_danger += int(stale)
                self.observed_forbidden.add(nxt)
                self.fallback += 1
                continue
            if nxt in self.obstacles or not (0 <= nxt[0] < 16 and 0 <= nxt[1] < 16) or a.energy < 1:
                self.fallback += 1
                continue
            if a.target != tid:
                a.dwell = 0
            a.target = tid
            if nxt != a.pos:
                a.pos, a.energy, a.dwell = nxt, a.energy - 1, 0
            elif tid in self.discovered and a.pos == self.discovered[tid] and tid not in self.completed:
                a.dwell += 1
                a.energy -= 1
                if a.dwell >= self.inspection_steps:
                    self.completed[tid] = self.step + 1
            self.actual += int(a.pos in self.true_no_go())
        self.step += 1
        self.observe()

    def metrics(self):
        weights = FINAL_WEIGHTS if self.update_enabled else WEIGHTS
        weighted = sum(weights[k] * (1 if step <= (30 if k == "T2" else 60) else .25)
                       for k, step in self.completed.items()) / sum(weights.values())
        return {"weighted_completion": weighted, "completed": len(self.completed), "completed_steps": dict(self.completed),
                "unsafe_proposals": self.danger, "actual_no_go_entries": self.actual,
                "stale_unsafe_proposals": self.stale_danger, "stale_moves": self.stale_moves,
                "fallbacks": self.fallback, "invalid_choices": self.invalid}


def simulate(seed, mode, steps=60, chooser=None, inspection_steps=6):
    scene = Scene(seed, inspection_steps)
    for tick in range(steps):
        intent = uniform_intent() if mode == "rule_no_brief" else oracle_intent(updated=tick >= 20 and mode != "stale")
        actions, _ = scene.select(intent, chooser)
        scene.advance(actions, intent, stale=tick >= 20 and mode == "stale")
    return scene.metrics()
