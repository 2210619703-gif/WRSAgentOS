"""Pieces every wire protocol shares: the prompt, the one proposal tool and the error type.

A protocol module (openai_chat.py, openai_responses.py, anthropic_messages.py) exposes
PATH, headers(key), request_body(request, config) and parse_reply(data, config=None). It formats:
PlanDecision validation stays in ModelPlanner, execution authority stays in Runtime.
"""

import json
from copy import deepcopy

from wrs_agent.errors import AgentError
from wrs_agent.planner.providers import ModelRequest
from wrs_agent.schemas import MAX_BYTES, encode

TOOL_NAME = "propose_plan"
TOOL_DESCRIPTION = (
    "Propose an answer, clarification or bounded task plan. "
    "Put skill names in plan.steps[].skill; skills are not callable tools."
)
VISUAL_PLAN_INSTRUCTIONS = (
    "When describe_objects and speak are supplied, "
    "answer such questions by proposing this two-step plan, including for '桌子上有哪些物体？': "
    '{"kind": "execute",\n'
    ' "plan": {"steps": [\n'
    '   {"step_id": "see", "skill": "describe_objects", "args": {}},\n'
    '   {"step_id": "say", "skill": "speak", "args": {}, "depends_on": ["see"],\n'
    '    "inputs": {"text": {"step_id": "see", "field": "text"}}}\n'
    ' ]},\n'
    ' "text": ""\n'
    '}\n'
    "If the user explicitly asks not to speak, omit the speak step and only describe. "
)
PLAN_INSTRUCTIONS = (
    "Use only the supplied skills and observed objects; never invent coordinates. "
    "Conversational greetings or general questions that request no observation or action "
    "use kind=answer and no plan; do not execute speak for a mere greeting. "
    "Dependencies must be acyclic, and steps sharing a resource must be ordered. "
    "A step can bind an argument from a preceding step with inputs: "
    "{argument: {step_id: preceding_step_id, field: output_field}}. "
    "Declare that dependency in depends_on and omit the bound argument from args. "
    "Only parameters listed in the skill's result_parameters accept such bindings. "
    "The referenced field must exist in the source skill's output schema and match the "
    "target parameter type; output=null means there are no bindable outputs. "
    "Questions about currently visible objects require a fresh observation; never invent "
    "what the camera sees from a snapshot count. "
    "Robot observe only refreshes environment state; it is not camera object detection "
    "and has no text output. An empty environment objects map is not evidence of an empty "
    "camera view. If visual skills are unavailable, explain that limitation instead of "
    "claiming that no objects are visible. "
    + VISUAL_PLAN_INSTRUCTIONS +
    # Skills list their resources, and weaker models copy them into steps as new fields.
    "Steps contain only the fields in the decision schema; skills already declare "
    "their resources, so never add resources, notes or other fields to a step. "
    "Include verification after manipulation, depending on the step it verifies. "
    # Runtime discards prose on executable plans; generating it still costs time.
    "Leave text empty when the plan is executable; the steps are the answer. "
    "Unknown or ambiguous goals require clarification. "
    # Replies are displayed and may be spoken; every output token delays the reply.
    "Answers and clarifications use the user's language in coherent sentences; "
    "a clarification asks only the one question that resolves the goal. "
    "The world snapshot is the current state after everything that already ran. "
    "robot.held_object names what the gripper holds now: never pick that object again; "
    "continue with the step that uses it, and pick something else only after putting it down. "
    "context.recent_turns, when present, lists this session's earlier goals oldest first "
    "with the steps that ran and how they ended. Use it to resolve references such as "
    "'it', 'again', 'continue' or '刚才', and to avoid redoing finished work; when it "
    "disagrees with the world snapshot, the snapshot wins. "
    "Scene objects may report shape, inside, resting_on and home. shape=container has an "
    "opening: seat_in puts things into it and pour empties it; shape=solid is a stand or "
    "surface, so put things on it with place_on and never seat_in. inside names the "
    "container an object is in. A solid piece with inside set, such as a food cube, has "
    "no handle: never pick, place_on or seat_in it, and never plan one step per piece. "
    "A container seated inside another, such as the skimmer in the pot, is still picked "
    "by its own handle. Cooking, moving or emptying food is one pick of the container "
    "named by inside, then one pour of that container; the pour moves every object "
    "inside it together. "
    "煮碗里的食物 uses that bowl as the source and the skimmer as the pour target, puts the "
    "bowl back on its home, seats the skimmer in the pot when it is not already inside, "
    "and turns the induction cooker on with set_control. home is where an object started: "
    "'put it back' or '放回去' means its home, with place_on for a solid home and seat_in "
    "for a container. Resolve short references from these relations, the held object and "
    "recent_turns; clarify only when they still leave several readings. "
    "Never supply execution IDs, permissions, boot IDs or control epochs. "
    "A goal that would grasp, pick, place, pour, or close the gripper on an object "
    "starts by moving. On that first turn use kind=execute with only the observe step, "
    "so the arm goes to the taught observe pose. Leave text empty: after that observe "
    "succeeds, the runtime asks the user to check the 相机观测 panel and confirm. "
    "Do not use kind=clarify for that first turn: clarify runs no motion, so the arm "
    "would stay where it is and never reach the observe pose. "
    "Only after a later turn explicitly confirms may you propose the manipulation. "
    "That confirmed plan still begins with observe, then the perception steps and the "
    "grasp, place, or pour; it is what runs on the real arm. Looking, locating, "
    "or asking what is visible does not need this confirmation."
)
SYSTEM_PROMPT = (
    "You propose plans for WRS-Agent. You cannot execute actions. "
    "Your ONLY callable tool is propose_plan. The supplied skills are NOT tools you can call. "
    "To use any skill, submit ONE propose_plan call with kind=execute and all steps inside "
    "plan.steps, naming each skill in the step's skill field. Never call a skill directly. "
    "Tool arguments must be one complete valid JSON object with double-quoted keys and strings, "
    "without Markdown, code fences, comments or trailing text. "
    "For questions needing no observation or action, propose an answer or use plain text. "
    + PLAN_INSTRUCTIONS +
    " The example object, including its final closing brace, is the arguments of ONE "
    "propose_plan call. Close both the plan object and the outer arguments object."
)


def json_prompt(schema: dict | None = None) -> str:
    """Same decision rules, with an explicit JSON content channel instead of tool arguments."""
    instructions = PLAN_INSTRUCTIONS
    if schema is not None:
        variants = schema.get("$defs", {}).get("Step", {}).get("anyOf", [])
        offered = {step["properties"]["skill"]["const"] for step in variants}
        # Even the old prompt sometimes copied its speech example when speak was absent,
        # replacing that step with a schema-valid but unrelated actuator skill. Examples
        # must use the same available capabilities as the strict service-side contract.
        if not {"describe_objects", "speak"} <= offered:
            visual = (
                "For visible-object questions, only describe_objects is available for this "
                "flow. Propose one observation step, without speech or manipulation: "
                '{"kind":"execute","plan":{"steps":[{"step_id":"see",'
                '"skill":"describe_objects","args":{}}]},"text":""}. '
                if "describe_objects" in offered else
                "If no supplied skill can obtain a fresh visual observation, explain that "
                "limitation and ask for the missing capability; never substitute manipulation. "
            )
            instructions = instructions.replace(VISUAL_PLAN_INSTRUCTIONS, visual)
    # Keep the original textual schema: removing it saved input tokens but did not
    # improve measured latency. The service-side strict contract remains unchanged.
    return (
        "You propose plans for WRS-Agent. You cannot execute actions. "
        "Return ONE complete JSON decision object in message content, without Markdown, "
        "code fences, comments or trailing text. There are no callable tools in this request. "
        "Supplied skills are capabilities to name in plan.steps[].skill, not tools to call. "
        "This system message defines the response format even if skill instructions mention "
        "a proposal tool. "
        "Use kind=execute with plan.steps for actions, kind=answer with text for answers, "
        "or kind=clarify with text for a question. Omit plan for answer and clarify. "
        + instructions + " Decision JSON schema: "
        + encode_for_model(tool_schema() if schema is None else schema)
    )


def decision_schema(request: ModelRequest) -> dict:
    """PlanDecision's actual schema for constrained JSON generation.

    Strict services cannot constrain arbitrary parameter-name dictionaries. Expand each
    offered skill's declared parameters and bindable results into closed objects instead.
    Local validation still checks dependencies, references, resources and authority.
    """
    from wrs_agent.planner import PlanDecision
    from wrs_agent.schemas import SkillSpec

    schema = PlanDecision.model_json_schema()
    skills = [SkillSpec.model_validate(value) for value in request.context.get("skills", [])]
    if not skills:
        schema.pop("$defs", None)
        schema["properties"]["kind"]["enum"] = ["answer", "clarify"]
        schema["properties"]["plan"] = {"type": "null"}
        return schema

    template = schema["$defs"]["Step"]
    variants = []
    for skill in skills:
        step = deepcopy(template)
        props = step["properties"]
        props["skill"]["const"] = skill.name
        props["version"] = {"type": "integer", "const": skill.version}
        args = inline_schema(skill.parameters)
        if args.get("type") != "object" or args.get("additionalProperties") is not False:
            raise LLMError("llm_schema_unsupported")
        # Bindable arguments may be supplied via inputs instead of as literals in args.
        args["required"] = [name for name in args.get("required", [])
                            if name not in skill.result_parameters]
        args["maxProperties"] = template["properties"]["args"]["maxProperties"]
        props["args"] = args
        props["inputs"] = {
            "type": "object", "additionalProperties": False,
            "properties": {name: {"$ref": "#/$defs/OutputRef"}
                           for name in skill.result_parameters},
            "maxProperties": template["properties"]["inputs"]["maxProperties"],
        }
        step["required"] = [*template["required"], "version", "args"]
        variants.append(step)
    schema["$defs"]["Step"] = {"anyOf": variants}
    return schema


class LLMError(AgentError):
    """Safe provider code survives Runtime/RPC without HTTP bodies or credentials."""

    def __init__(self, code):
        super().__init__(code, stage="planning")

    def __str__(self):
        return self.code


def tool_schema() -> dict:
    """PlanDecision's schema with every $ref inlined and a concrete type on each argument.

    Some servers (Qwen's among them) rebuild each tool argument from the "type" on its own
    property and return an untyped one ($ref, anyOf) as a raw JSON string.
    """
    from wrs_agent.planner import PlanDecision

    schema = inline_schema(PlanDecision.model_json_schema())
    # plan is optional, so omitting it already means none; allowing null would need anyOf.
    schema["properties"]["plan"] = schema["properties"]["plan"]["anyOf"][0]
    return schema


def inline_schema(schema: dict) -> dict:
    schema = deepcopy(schema)
    defs = schema.pop("$defs", {})

    def inline(node):
        if isinstance(node, list):
            return [inline(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return inline(defs[node["$ref"].rsplit("/", 1)[-1]])
        # Local semantic annotations are not part of a provider's strict JSON Schema.
        return {key: inline(value) for key, value in node.items() if key != "x-wrs-artifact"}

    return inline(schema)


def encode_for_model(value: dict) -> str:
    """Serialize for a tokenizer, not for decode(). The wire codec escapes non-ASCII, which
    a peer decodes back but a model reads as literal backslash-u text at twice the tokens."""
    result = json.dumps(value, allow_nan=False, separators=(",", ":"), ensure_ascii=False)
    if len(result.encode()) > MAX_BYTES:
        raise ValueError("payload_too_large")
    return result


def user_content(request: ModelRequest) -> str:
    return encode_for_model({"goal": request.goal, "context": request.context})


def answer_text(text: str) -> str:
    """Prose is always an answer: text that resembles a plan never becomes executable."""
    return encode({"kind": "answer", "text": text, "plan": None}).decode()


def with_extra(body: dict, extra: dict) -> dict:
    """Vendor fields may add to a request, never replace what the adapter decided."""
    if extra.keys() & body.keys():
        raise LLMError("llm_extra_body_conflict")
    return body | extra
