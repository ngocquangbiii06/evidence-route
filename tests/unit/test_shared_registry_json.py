"""Unit tests for evidence_route.shared.tool_registry, json_utils, and leaf-DAG boundaries."""

from __future__ import annotations

import ast
import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import BaseModel

from evidence_route.contracts import LLMResponse, LLMUsage
from evidence_route.llm.base import ReplayCacheMissError
from evidence_route.shared.json_utils import (
    is_replay_miss_error,
    json_default,
    parse_llm_json_model,
    serialize_llm_raw_output,
)
from evidence_route.shared.tool_registry import (
    AGENT_ALLOWED_TOOLS,
    ALLOWED_TOOLS,
    BI_ALLOWED_TOOLS,
    LIVE_OPT_IN_TOOLS,
    SPECIALIST_AGENTS,
    TOOL_TO_AGENT,
)


class _SampleModel(BaseModel):
    name: str
    count: int


def test_tool_registry_invariants() -> None:
    assert SPECIALIST_AGENTS == frozenset({"legal", "bi", "receipt"})
    assert set(AGENT_ALLOWED_TOOLS.keys()) == SPECIALIST_AGENTS
    assert AGENT_ALLOWED_TOOLS["bi"] == BI_ALLOWED_TOOLS
    union_tools = set().union(*AGENT_ALLOWED_TOOLS.values())
    assert union_tools == set(ALLOWED_TOOLS)
    assert LIVE_OPT_IN_TOOLS == frozenset({"receipt_extract_image"})
    for tool in ALLOWED_TOOLS | LIVE_OPT_IN_TOOLS:
        assert tool in TOOL_TO_AGENT
        assert TOOL_TO_AGENT[tool] in SPECIALIST_AGENTS


def test_json_default_handles_decimal_path_and_model() -> None:
    payload = {
        "amount": Decimal("123.45"),
        "path": Path("data/receipts/r0001.json"),
        "model": _SampleModel(name="ok", count=2),
    }
    encoded = json.dumps(payload, default=json_default, sort_keys=True)
    decoded = json.loads(encoded)
    assert decoded == {
        "amount": "123.45",
        "model": {"count": 2, "name": "ok"},
        "path": "data/receipts/r0001.json",
    }
    with pytest.raises(TypeError):
        json_default(object())


def test_is_replay_miss_error_matches_expected_exceptions() -> None:
    assert is_replay_miss_error(ReplayCacheMissError("missing"))
    assert not is_replay_miss_error(IndexError())
    assert not is_replay_miss_error(KeyError("missing"))
    assert not is_replay_miss_error(FileNotFoundError("no file"))
    assert not is_replay_miss_error(TypeError("replay"))
    assert not is_replay_miss_error(RuntimeError("LLM replay cache miss"))
    assert not is_replay_miss_error(ValueError("bad snapshot"))


def test_serialize_llm_raw_output_combines_content_and_parsed() -> None:
    usage = LLMUsage(tokens_in=1, tokens_out=1)
    empty = LLMResponse(content="   ", parsed=None, usage=usage, model="m")
    assert serialize_llm_raw_output(empty) is None

    with_model = LLMResponse.model_construct(
        content="hello",
        parsed=_SampleModel(name="a", count=1),
        usage=usage,
        model="m",
    )
    assert serialize_llm_raw_output(with_model) == 'hello\n{"name": "a", "count": 1}'

    with_dict = LLMResponse(content=None, parsed={"k": Decimal("1.5")}, usage=usage, model="m")
    assert serialize_llm_raw_output(with_dict) == '{"k": "1.5"}'


def test_parse_llm_json_model_variants() -> None:
    usage = LLMUsage(tokens_in=1, tokens_out=1)
    direct = LLMResponse.model_construct(
        content=None,
        parsed=_SampleModel(name="x", count=3),
        usage=usage,
        model="m",
    )
    assert parse_llm_json_model(direct, _SampleModel) == _SampleModel(name="x", count=3)

    from_dict = LLMResponse(parsed={"name": "y", "count": 4}, usage=usage, model="m")
    assert parse_llm_json_model(from_dict, _SampleModel) == _SampleModel(name="y", count=4)

    bad_dict = LLMResponse(
        content='{"name": "fallback", "count": 9}',
        parsed={"name": "bad"},
        usage=usage,
        model="m",
    )
    assert parse_llm_json_model(bad_dict, _SampleModel) is None

    fenced = LLMResponse(
        content='Here:\n```json\n{"name": "z", "count": 5}\n```',
        usage=usage,
        model="m",
    )
    assert parse_llm_json_model(fenced, _SampleModel) == _SampleModel(name="z", count=5)

    braced = LLMResponse(
        content='prefix {"name": "w", "count": 6} suffix',
        usage=usage,
        model="m",
    )
    assert parse_llm_json_model(braced, _SampleModel) == _SampleModel(name="w", count=6)


def test_shared_package_respects_leaf_dag_boundary() -> None:
    shared_dir = Path(__file__).resolve().parents[2] / "src" / "evidence_route" / "shared"
    allowed_top = set(sys.stdlib_module_names) | {"pydantic", "evidence_route"}
    allowed_er = ("evidence_route.contracts", "evidence_route.shared")
    for py_file in sorted(shared_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top in allowed_top, f"Forbidden import {alias.name} in {py_file.name}"
                    if top == "evidence_route":
                        assert alias.name in allowed_er or alias.name.startswith(
                            tuple(f"{p}." for p in allowed_er)
                        ), f"Forbidden internal import {alias.name} in {py_file.name}"
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".", 1)[0]
                assert top in allowed_top, f"Forbidden import {node.module} in {py_file.name}"
                if top == "evidence_route":
                    assert node.module in allowed_er or node.module.startswith(
                        tuple(f"{p}." for p in allowed_er)
                    ), f"Forbidden internal import {node.module} in {py_file.name}"
