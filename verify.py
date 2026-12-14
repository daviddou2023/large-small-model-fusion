"""Checks for leakage, budget accounting, staleness, fallback and determinism."""
import json

from closed_loop import changed
from probes import bits, summary
from prototype import World, score_one


def main():
    a, b = World.make(42), World.make(42)
    assert a.view() == b.view()
    assert a.rule() == b.rule()
    assert score_one(a, a.rule()) == score_one(b, b.rule())
    hidden = {tid: tuple(t["cell"]) for tid, t in a.targets.items() if tid not in a.found}
    view = a.view()
    assert not any(str(k) in [t["id"] for t in view["known_targets"]] for k in hidden)
    assert bits(view) == len(json.dumps(view, separators=(",", ":"), ensure_ascii=False).encode()) * 8
    assert all(bits(summary(view, mode)) <= bits(view) for mode in ("fixed", "uniform", "task"))
    before = a.metrics()["invalid_proposals"]
    a.apply({"agent": 0, "goal": [99, 99]})
    assert a.metrics()["invalid_proposals"] == before + 1
    old = a.view()
    a.targets["0"]["priority"] += 1
    a.found.add("0")
    assert changed(a, old)
    print("5 checks passed")


if __name__ == "__main__":
    main()
