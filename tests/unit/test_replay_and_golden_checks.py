"""Synthetic verification inputs only, including replayed Anthropic tool turns."""

import importlib
import json
from pathlib import Path
from typing import Any

import pytest

from evidence_route.contracts import LLMMessage, LLMResponse, LLMToolCall, LLMUsage
from evidence_route.llm.anthropic import AnthropicLLMClient


@pytest.fixture(autouse=True)
def scripts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))


@pytest.mark.parametrize("name", ["dev", "synthetic_check"])
@pytest.mark.parametrize("ids", [[], ["a", "b"], ["b"]])
def test_population_cannot_be_waived(tmp_path: Path, name: str, ids: list[str]) -> None:
    gc = importlib.import_module("golden_check")
    gc.write_dataset(name, {"M": {"a": {}}}, tmp_path)
    allow = gc.Allowance(case_ids=frozenset({"a"}.symmetric_difference(ids)), max_changed=2)
    fresh = {"M": {cid: {} for cid in ids}}
    problems = gc.verify_dataset(name, fresh, tmp_path, allow)
    assert f"{name}: case population differs for M" in problems
    assert all(gc.blind_key(name, cid) not in str(problems) for cid in ("a", "b"))


def test_unwaived_replay_gate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = importlib.import_module("replay_check")
    cases, expected = {}, {}
    for v in rc.G2_VARIANTS:
        (tmp_path / v / "llm").mkdir(parents=True)
        expected[v] = {f"synthetic{i}": "a" * 64 for i in range(80)}
        cases[v] = {cid: rc.CaseOutcome([], digest, 0) for cid, digest in expected[v].items()}
    collected = rc.Collected(cases, {v: set() for v in cases})
    args = ["--replay-dir", str(tmp_path), "--manifest", str(tmp_path / "manifest.json")]
    assert rc.main(["--write", *args], collect=lambda _: collected) == 0
    allow, outputs = tmp_path / "allow.json", tmp_path / "outputs.json"
    entry = {"rule": "test", "reason": "changed", "case_ids": ["synthetic0"]}
    allow.write_text(json.dumps({"variants": {"M_v3": [entry]}}))
    args += ["--allow-output-diff", str(allow), "--expected-outputs", str(outputs)]
    row = cases["M_v3"]["synthetic0"]
    row.output_sha256 = "b" * 64

    def verify() -> int:
        return rc.main(["--verify", *args], collect=lambda _: collected)

    for raw in ("{", "[]", "{}", json.dumps(expected)):
        outputs.write_text(raw)
        assert verify() == 1
    err = capsys.readouterr().err
    assert "1 drifted" in err and "synthetic" not in err
    expected["M_v3"]["synthetic0"] = row.output_sha256
    outputs.write_text(json.dumps(expected))
    assert verify() == 0
    assert "240/240 case-variants, 0 misses" in capsys.readouterr().out
    row.misses = 1
    assert verify() == 1
    row.misses = 0
    expected["M_v3"].clear()
    outputs.write_text(json.dumps(expected))
    assert verify() == 1


def test_replayed_thinking_blocks_expire_except_active_turns() -> None:
    client = AnthropicLLMClient(api_key="offline")
    usage = LLMUsage(tokens_in=1, tokens_out=1)

    def calls(i: int) -> list[LLMToolCall]:
        return [LLMToolCall(id=str(i), name="lookup", arguments={})]

    def first_block(i: int) -> Any:
        msg = LLMMessage(role="assistant", tool_calls=calls(i))
        return client._convert_messages([msg])[1][0]["content"][0]["type"]

    for i in range(1000):
        response = LLMResponse(usage=usage, model=client.model, tool_calls=calls(i))
        client._on_replay_hit(response, {"anthropic_content": [{"type": "thinking"}]})
        assert first_block(0) == "thinking"
    assert first_block(744) == "tool_use"
    assert first_block(745) == "thinking"
