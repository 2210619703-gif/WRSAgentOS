import json

import pytest

from wrs_agent.planner import PlanDecision, _bind_dependencies
from wrs_agent.runtime import _confirms, _grasp_confirm_after_observe, _observe_first, _refuses
from wrs_agent.schemas import Plan, Step


@pytest.mark.parametrize("text", ["确认", "确认抓取橙子", "好的", "是的", "可以。", "OK"])
def test_yes_confirms(text):
    assert _confirms(text)


@pytest.mark.parametrize("text", ["画面里是什么？", "不要抓", "取消", "这是橙子吗", "回到零位"])
def test_questions_and_refusals_do_not_confirm(text):
    assert not _confirms(text)


@pytest.mark.parametrize("text", ["不要抓", "别动", "取消", "算了", "等一下", "停", "No"])
def test_refusals_are_never_left_to_the_model(text):
    assert _refuses(text)


@pytest.mark.parametrize("text", ["没错，动手吧", "画面看着没问题", "这是橙子吗", "回到零位"])
def test_other_replies_are_read_by_the_model(text):
    assert not _refuses(text) and not _confirms(text)


def test_model_inputs_become_dependencies():
    reply = json.dumps({"kind": "execute", "plan": {"steps": [
        {"step_id": "locate", "skill": "locate_object", "args": {"target": "orange"}},
        {"step_id": "segment", "skill": "segment_region", "args": {},
         "inputs": {"location_id": {"step_id": "locate", "field": "location_id"}}},
    ]}})
    with pytest.raises(ValueError):
        PlanDecision.model_validate_json(reply)
    decision = PlanDecision.model_validate_json(_bind_dependencies(reply))
    assert decision.plan.steps[1].depends_on == ["locate"]


def test_unparsable_reply_is_left_for_validation():
    assert _bind_dependencies('{"kind":"execute",') == '{"kind":"execute",'


def test_unconfirmed_grasp_stops_at_observe_then_asks():
    pick = Plan(steps=[
        Step(step_id="observe", skill="observe"),
        Step(step_id="pick", skill="pick", args={"object": "orange"}, depends_on=["observe"]),
    ])
    first = _observe_first("抓取橙子", pick)
    assert [step.skill for step in first.steps] == ["observe"]
    assert _grasp_confirm_after_observe("抓取橙子", first)
    assert _observe_first("看看桌上有什么", pick) is pick
    assert _grasp_confirm_after_observe("去观察位置", first) is None
