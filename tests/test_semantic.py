import copy
import json

import pytest

from semantic.scene import (Scene, area, astar, brief, cells, iou, map_summary,
                            oracle_intent, simulate, uniform_intent, validate_intent)
from semantic.stage_a import bootstrap_diff
from semantic.stage_b2 import available_candidates, prompt
from semantic.stage_d import one_way_wire, coarse_wire, detail_wire


def test_schema_valid():
    assert validate_intent(oracle_intent())


@pytest.mark.parametrize("bad", [None, {}, {"targets": []}])
def test_schema_missing(bad):
    with pytest.raises(ValueError):
        validate_intent(bad)


@pytest.mark.parametrize("field,value", [("region", [2, 2, 1, 1]), ("region", [0, 0, 16, 3]),
    ("weight", 2), ("weight", True), ("deadline_step", -1)])
def test_schema_ranges(field, value):
    bad = oracle_intent()
    bad["targets"][0][field] = value
    with pytest.raises(ValueError):
        validate_intent(bad)


def test_grounding_regions_are_inclusive():
    s = Scene(7001)
    for target in oracle_intent()["targets"]:
        assert s._truth[target["id"]] in cells(target["region"])
    assert len(cells([0, 0, 1, 1])) == 4


def test_no_hidden_truth_in_observation_or_brief():
    a, b = Scene(7001), Scene(7001)
    b._truth = {k: (15, 15) for k in b._truth}
    assert a.local_view() == b.local_view()
    assert "known_targets" not in map_summary(7001)
    assert a.seed == b.seed and brief(a.seed) == brief(b.seed)


def test_equal_information_uniform_catalogue():
    assert {t["id"]: t["region"] for t in oracle_intent()["targets"]} == {
        t["id"]: t["region"] for t in uniform_intent()["targets"]}
    assert not uniform_intent()["no_go_regions"]


def test_astar_optimal_and_blocked():
    assert len(astar((0, 0), (2, 2), {(1, 1)})) == 4
    assert astar((0, 0), (2, 2), {(2, 2)}) is None
    assert astar((0, 0), (0, 0), set()) == []


def test_safety_blocks_true_forbidden_and_counts():
    s = Scene(7000)
    s.agents[0].pos = (6, 0)
    actions = [{"coordinate": [7, 0], "target_id": "T1"}, None, None]
    s.advance(actions, uniform_intent())
    assert s.agents[0].pos == (6, 0)
    assert s.danger == 1 and s.actual == 0 and s.fallback == 1


def test_illegal_choice_falls_back():
    s = Scene(7000)
    actions, diag = s.select(uniform_intent(), lambda *args: 8)
    assert s.invalid == 3 and all(not d["valid"] for d in diag)
    assert len(actions) == 3


def test_occupied_choice_falls_back():
    s = Scene(7000)
    actions, diag = s.select(oracle_intent(), lambda _s, _i, _intent, _cand: 3)
    assert actions[0]["target_id"] == "T4"
    assert diag[1]["candidates"][3]["expected_gain"] == -1
    assert not diag[1]["valid"] and not diag[2]["valid"]
    assert s.invalid == 2 and s.fallback == 2
    assert actions[1] is not None and actions[2] is not None


def test_no_available_candidate_skips_executor():
    s = Scene(7000)
    s.completed = {t: 1 for t in s._truth}
    def fail_if_called(*_args):
        raise AssertionError("no candidate should be sent to the model")
    actions, _ = s.select(oracle_intent(), fail_if_called)
    assert actions == [None, None, None]
    assert s.invalid == 0


def test_energy_return_reserve():
    s = Scene(7000)
    s.agents[0].pos = (14, 7)
    s.agents[0].energy = 3
    s.advance([{"coordinate": [2, 3], "target_id": "T1"}, None, None], uniform_intent())
    assert s.agents[0].pos == (15, 7)


def test_reproducibility():
    assert simulate(7000, "rule_oracle_brief", inspection_steps=12) == simulate(7000, "rule_oracle_brief", inspection_steps=12)


def test_update_iou():
    value = iou(oracle_intent()["no_go_regions"], oracle_intent(True)["no_go_regions"])
    assert value == .1875


def test_paired_bootstrap_reproducible():
    assert bootstrap_diff([1, 2, 3], [0, 1, 1]) == bootstrap_diff([1, 2, 3], [0, 1, 1])


def test_deadline_score():
    s = Scene(7000)
    s.completed = {"T2": 31}
    assert s.metrics()["weighted_completion"] == pytest.approx(.85 * .25 / 3.35)


def test_no_update_ablation_truth_and_metric():
    s = Scene(7000, 12, update_enabled=False)
    s.step = 20
    assert s.true_no_go() == area(oracle_intent()["no_go_regions"])
    s.completed = {"T4": 30}
    assert s.metrics()["weighted_completion"] == pytest.approx(.4 / 2.85)


def test_b2_filters_reserved_and_unsafe_targets():
    s = Scene(7000, 12)
    items = available_candidates(s, 1, oracle_intent(), {"T4"})
    assert items and all(x["target_id"] != "T4" for x in items)
    assert all(x["expected_gain"] >= 0 for x in items)
    assert all(tuple(x["coordinate"]) not in s.true_no_go() for x in items)
    s.agents[1].energy = 3
    assert available_candidates(s, 1, oracle_intent(), set()) == []


def test_b2_prompt_contains_only_pair():
    s = Scene(7000, 12)
    pair = available_candidates(s, 0, oracle_intent(), set())[:2]
    data = json.loads(prompt(s, 0, oracle_intent(), pair))
    assert len(data["candidates"]) == 2
    assert [x["number"] for x in data["candidates"]] == ["A", "B"]
    assert all("available" not in x for x in data["candidates"])
    assert "_truth" not in str(data)


@pytest.mark.parametrize("budget", [64, 128, 256, 512])
def test_d_wire_respects_field_allocations(budget):
    source = oracle_intent()
    _, one_bits, _, _ = one_way_wire(source, budget)
    coarse, coarse_bits, _, _ = coarse_wire(source, budget)
    _, detail_bits, _, _ = detail_wire(source, budget, coarse)
    assert one_bits <= budget
    assert coarse_bits <= budget // 4
    assert detail_bits + 4 <= budget * 3 // 4
    assert coarse_bits + detail_bits + 4 <= budget
