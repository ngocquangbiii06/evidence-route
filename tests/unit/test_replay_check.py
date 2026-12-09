"""Unit tests for the G2-v3 replay-only equivalence harness (scripts/replay_check.py)."""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_REAL_REPLAY = _ROOT / "tmp" / "w1_live_g2_v3" / "rep_1"
_REAL_MANIFEST = _ROOT / "tests" / "golden" / "g2_v3_manifest.json"


def _load(name: str) -> Any:
    scripts = str(_ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    return importlib.import_module(name)


common = _load("_golden_common")
rc = _load("replay_check")

PLAN = {"c1": 2, "c2": 0, "c3": 1}


@dataclass(frozen=True)
class FakeCase:
    case_id: str
    query: str = "SECRET_QUERY_TEXT"
    attached_receipt_ids: tuple[str, ...] = ()


class FakeRunner:
    """Swallows replay misses like the production fallbacks (T01) with a constant output."""

    def __init__(self, llm: Any, *, drop_last: bool = False, extra_call: bool = False) -> None:
        self.llm = llm
        self.drop_last = drop_last
        self.extra_call = extra_call

    async def run(self, query: str, **kwargs: Any) -> Any:
        from evidence_route.contracts import LLMMessage

        case_id = kwargs["run_id"].rsplit("_", 1)[-1]
        calls = PLAN[case_id] - (1 if self.drop_last and PLAN[case_id] else 0)
        calls += 1 if self.extra_call and not PLAN[case_id] else 0
        for index in range(calls):
            message = LLMMessage(role="user", content=f"{case_id} prompt {index}")
            try:
                await self.llm.complete([message])
            except RuntimeError:
                continue
        return SimpleNamespace(
            response={"answer": case_id},
            evidence=[],
            plan=None,
            states_visited=["respond"],
            trace=[],
        )


def _collect(replay_dir: Path, **flags: Any) -> Any:
    cases = [FakeCase(cid) for cid in PLAN]
    return rc.collect_replay(
        replay_dir,
        cases=cases,
        runner_factory=lambda variant, pool, llm: FakeRunner(llm, **flags),
        pool=common.RecordingPool(object()),
    )


def _populate(replay_dir: Path) -> None:
    from evidence_route.contracts import LLMResponse, LLMUsage

    for variant in rc.G2_VARIANTS:
        (replay_dir / variant / "llm").mkdir(parents=True)
    payload = LLMResponse(
        content="x", usage=LLMUsage(tokens_in=1, tokens_out=1), model=rc.MODEL
    ).model_dump(mode="json")
    first = _collect(replay_dir)
    for variant, cases in first.cases.items():
        for outcome in cases.values():
            for key in outcome.lookup_keys:
                path = replay_dir / variant / "llm" / f"{key}.json"
                path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def recorded(tmp_path: Path) -> tuple[Path, Path]:
    replay_dir = tmp_path / "replay"
    _populate(replay_dir)
    collected = _collect(replay_dir)
    assert not any(o.misses for v in collected.cases.values() for o in v.values())
    manifest_path = tmp_path / "manifest.json"
    manifest = rc.build_manifest(rc.inventory(replay_dir), collected)
    common.write_golden_bytes(manifest_path, manifest)
    return replay_dir, manifest_path


def _problems(replay_dir: Path, manifest_path: Path, **flags: Any) -> list[str]:
    return rc.verify_manifest(replay_dir, manifest_path, _collect(replay_dir, **flags))


def test_roundtrip_is_clean_and_manifest_holds_no_raw_text(recorded: tuple[Path, Path]) -> None:
    replay_dir, manifest_path = recorded
    assert _problems(replay_dir, manifest_path) == []
    raw = manifest_path.read_bytes()
    assert common.find_format_violations(raw) == []
    manifest = json.loads(raw)
    assert set(manifest) == {
        "schema_version",
        "dataset",
        "model",
        "variants",
        "replay_inventory",
        "cases",
    }
    assert manifest["variants"] == ["M_v3", "S_v3", "K_v3"]
    assert manifest["cases"]["M_v3"]["c2"]["lookup_keys"] == []
    assert len(manifest["cases"]["K_v3"]["c1"]["lookup_keys"]) == 2
    assert "prompt" not in raw.decode() and "SECRET_QUERY_TEXT" not in raw.decode()


def test_negative_control_missing_record_caught_despite_fallback(
    recorded: tuple[Path, Path],
) -> None:
    replay_dir, manifest_path = recorded
    victim = sorted((replay_dir / "M_v3" / "llm").glob("*.json"))[0]
    victim.unlink()
    collected = _collect(replay_dir)
    assert sum(o.misses for o in collected.cases["M_v3"].values()) == 1
    problems = rc.verify_manifest(replay_dir, manifest_path, collected)
    assert any("replay miss" in line for line in problems)
    assert not any("output_sha256" in line for line in problems)


def test_negative_control_dropped_final_call_caught(recorded: tuple[Path, Path]) -> None:
    replay_dir, manifest_path = recorded
    collected = _collect(replay_dir, drop_last=True)
    assert all(o.misses == 0 for v in collected.cases.values() for o in v.values())
    problems = rc.verify_manifest(replay_dir, manifest_path, collected)
    assert any("M_v3 c1: lookup_keys differ" in line for line in problems)
    assert any("S_v3 c3: lookup_keys differ" in line for line in problems)
    assert not any("replay miss" in line or "output_sha256" in line for line in problems)


def test_zero_call_case_gaining_a_call_is_caught(recorded: tuple[Path, Path]) -> None:
    replay_dir, manifest_path = recorded
    problems = _problems(replay_dir, manifest_path, extra_call=True)
    assert any("K_v3 c2: lookup_keys differ" in line for line in problems)
    assert any("K_v3 c2: replay miss" in line for line in problems)


def test_tampered_replay_file_fails_inventory(recorded: tuple[Path, Path]) -> None:
    replay_dir, manifest_path = recorded
    victim = sorted((replay_dir / "S_v3" / "llm").glob("*.json"))[0]
    victim.write_bytes(victim.read_bytes() + b" ")
    problems = _problems(replay_dir, manifest_path)
    assert any(line.startswith("S_v3: inventory changed") for line in problems)


def test_extra_replay_file_fails_inventory(recorded: tuple[Path, Path]) -> None:
    replay_dir, manifest_path = recorded
    (replay_dir / "K_v3" / "llm" / "extra.json").write_text("{}", encoding="utf-8")
    assert any(
        "K_v3: inventory unexpected" in line for line in _problems(replay_dir, manifest_path)
    )


def test_output_digest_drift_is_caught(recorded: tuple[Path, Path]) -> None:
    replay_dir, manifest_path = recorded
    manifest = json.loads(manifest_path.read_bytes())
    manifest["cases"]["M_v3"]["c1"]["output_sha256"] = "0" * 64
    common.write_golden_bytes(manifest_path, manifest)
    problems = _problems(replay_dir, manifest_path)
    assert problems == ["M_v3 c1: output_sha256 differs"]


def test_missing_replay_dir_fails_cli_nonzero(tmp_path: Path) -> None:
    manifest = tmp_path / "m.json"
    manifest.write_text("{}", encoding="utf-8")
    cmd = [sys.executable, str(_ROOT / "scripts" / "replay_check.py"), "--verify"]
    cmd += ["--replay-dir", str(tmp_path / "absent"), "--manifest", str(manifest)]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False, cwd=_ROOT)
    assert done.returncode == 1
    assert "replay dir missing" in done.stderr


def test_missing_variant_llm_dir_fails(recorded: tuple[Path, Path]) -> None:
    replay_dir, _ = recorded
    (replay_dir / "K_v3" / "llm").rename(replay_dir / "K_v3" / "gone")
    assert rc.missing_dir_problems(replay_dir) == ["K_v3: llm dir missing"]


def test_write_refuses_when_any_lookup_missed(tmp_path: Path) -> None:
    replay_dir = tmp_path / "replay"
    for variant in rc.G2_VARIANTS:
        (replay_dir / variant / "llm").mkdir(parents=True)
    out = tmp_path / "manifest.json"
    code = rc.main(
        ["--write", "--replay-dir", str(replay_dir), "--manifest", str(out)],
        collect=_collect,
    )
    assert code == 1
    assert not out.exists()


def test_write_refuses_when_replay_files_unconsumed(
    recorded: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    replay_dir, _ = recorded
    out = tmp_path / "unconsumed.json"
    code = rc.main(
        ["--write", "--replay-dir", str(replay_dir), "--manifest", str(out)],
        collect=lambda d: _collect(d, drop_last=True),
    )
    assert code == 1
    assert not out.exists()
    assert "unconsumed replay" in capsys.readouterr().err


def test_main_write_then_verify_exit_zero(
    recorded: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    replay_dir, _ = recorded
    out = tmp_path / "again.json"
    args = ["--replay-dir", str(replay_dir), "--manifest", str(out)]
    assert rc.main(["--write", *args], collect=_collect) == 0
    assert rc.main(["--verify", *args], collect=_collect) == 0
    assert "G2 OK: 9/9 case-variants, 0 misses" in capsys.readouterr().out


def test_replay_dir_resolution_prefers_arg_then_env() -> None:
    env = {rc.ENV_REPLAY_DIR: "from_env"}
    assert rc.resolve_replay_dir(Path("arg"), env) == Path("arg")
    assert rc.resolve_replay_dir(None, env) == Path("from_env")
    assert rc.resolve_replay_dir(None, {}) == rc.DEFAULT_REPLAY_DIR


def test_scoped_key_matches_eval_runner_recorder(tmp_path: Path) -> None:
    from eval.runner import _CaseIsolatedReplayStore

    recorder = _CaseIsolatedReplayStore(base_dir=tmp_path)
    recorder.set_active_case("c9")
    logical = ("a" * 64, "b" * 64)
    for key in logical:
        assert recorder.get_llm(key) is None
        recorder.put_llm(key, {"x": 1})
    mine = rc.LookupRecordingStore(tmp_path)
    mine.set_active_case("c9")
    for key in logical:
        assert mine.get_llm(key) == {"x": 1}
    assert [item.hit for item in mine.lookups] == [True, True]
    assert [item.logical_key for item in mine.lookups] == list(logical)


@pytest.mark.skipif(
    not (_REAL_REPLAY.is_dir() and _REAL_MANIFEST.is_file()),
    reason="local w1_live_g2_v3/rep_1 or g2_v3_manifest.json not present (W1-C2)",
)
def test_real_replay_inventory_matches_committed_manifest() -> None:
    manifest = json.loads(_REAL_MANIFEST.read_bytes())
    inventory = rc.inventory(_REAL_REPLAY)
    assert set(inventory) == {"M_v3", "S_v3", "K_v3"}
    assert all(inventory.values())
    assert inventory == manifest["replay_inventory"]
    assert all(len(manifest["cases"][v]) == 80 for v in rc.G2_VARIANTS)


# --- --allow-output-diff (W2-R1c): waives only declared output_sha256 changes ---------------------


def _tamper(manifest_path: Path, variant: str, case_id: str) -> None:
    manifest = json.loads(manifest_path.read_bytes())
    manifest["cases"][variant][case_id]["output_sha256"] = "0" * 64
    common.write_golden_bytes(manifest_path, manifest)


def _allow_file(tmp_path: Path, variants: Any) -> Path:
    path = tmp_path / "allow_output_diff.json"
    path.write_text(json.dumps(variants if variants is None else {"variants": variants}))
    return path


def _entry(*case_ids: str) -> dict[str, Any]:
    return {
        "rule": "post-llm normalisation",
        "reason": "deterministic fix",
        "case_ids": [*case_ids],
    }


def _verify(recorded: tuple[Path, Path], allow: Path | None, **flags: Any) -> tuple[int, str]:
    replay_dir, manifest_path = recorded
    argv = ["--verify", "--replay-dir", str(replay_dir), "--manifest", str(manifest_path)]
    argv += [] if allow is None else ["--allow-output-diff", str(allow)]
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
        code = rc.main(argv, collect=lambda d: _collect(d, **flags))
    return code, stderr.getvalue()


def test_declared_output_change_is_waived_and_bytes_stay_canonical(
    recorded: tuple[Path, Path], tmp_path: Path
) -> None:
    replay_dir, manifest_path = recorded
    _tamper(manifest_path, "M_v3", "c1")
    allow = _allow_file(tmp_path, {"M_v3": [_entry("c1")]})
    allowed, bad = rc.load_allow_output_diff(allow)
    assert bad == [] and allowed == {"M_v3": {"c1"}}
    assert _problems(replay_dir, manifest_path) == ["M_v3 c1: output_sha256 differs"]
    assert rc.verify_manifest(replay_dir, manifest_path, _collect(replay_dir), allowed) == []
    assert _verify(recorded, allow) == (0, "")


def test_undeclared_output_change_still_fails(recorded: tuple[Path, Path], tmp_path: Path) -> None:
    _, manifest_path = recorded
    _tamper(manifest_path, "M_v3", "c1")
    _tamper(manifest_path, "K_v3", "c3")
    code, err = _verify(recorded, _allow_file(tmp_path, {"M_v3": [_entry("c1")]}))
    assert code == 1 and "K_v3 c3: output_sha256 differs" in err
    assert "M_v3 c1" not in err
    assert _verify(recorded, None)[0] == 1
    # a declaration is per variant: M_v3 c3 cannot cover K_v3 c3
    assert _verify(recorded, _allow_file(tmp_path, {"M_v3": [_entry("c1", "c3")]}))[0] == 1


def test_declared_but_unchanged_output_fails(recorded: tuple[Path, Path], tmp_path: Path) -> None:
    _, manifest_path = recorded
    _tamper(manifest_path, "M_v3", "c1")
    allow = _allow_file(tmp_path, {"M_v3": [_entry("c1", "c2")]})
    code, err = _verify(recorded, allow)
    assert code == 1
    assert "M_v3 c2: declared in allow-output-diff but output_sha256 unchanged" in err
    assert "M_v3 c1" not in err


def test_declared_case_never_waives_replay_miss(
    recorded: tuple[Path, Path], tmp_path: Path
) -> None:
    replay_dir, manifest_path = recorded
    _tamper(manifest_path, "M_v3", "c1")
    victim = sorted((replay_dir / "M_v3" / "llm").glob("*.json"))[0]
    victim.unlink()
    code, err = _verify(recorded, _allow_file(tmp_path, {"M_v3": [_entry("c1")]}))
    assert code == 1
    assert "replay miss" in err and "M_v3 c1: output_sha256 differs" not in err


def test_declared_case_never_waives_lookup_key_drift(
    recorded: tuple[Path, Path], tmp_path: Path
) -> None:
    _, manifest_path = recorded
    for variant, case_id in (("M_v3", "c1"), ("S_v3", "c3"), ("K_v3", "c1")):
        _tamper(manifest_path, variant, case_id)
    allow = _allow_file(
        tmp_path, {v: [_entry(c)] for v, c in (("M_v3", "c1"), ("S_v3", "c3"), ("K_v3", "c1"))}
    )
    assert _verify(recorded, allow)[0] == 0
    code, err = _verify(recorded, allow, drop_last=True)
    assert code == 1
    assert "M_v3 c1: lookup_keys differ" in err and "S_v3 c3: lookup_keys differ" in err
    assert "output_sha256 differs" not in err


@pytest.mark.parametrize(
    "variants",
    [
        {"X_v3": [_entry("c1")]},
        {"M_v3": [{**_entry("c1"), "extra": 1}]},
        {"M_v3": [{"rule": "r", "case_ids": ["c1"]}]},
        {"M_v3": [{**_entry("c1"), "rule": " "}]},
        {"M_v3": [{**_entry("c1"), "reason": 3}]},
        {"M_v3": [_entry()]},
        {"M_v3": [_entry("")]},
        {"M_v3": [_entry("c1", "c1")]},
        {"M_v3": [_entry("c1"), _entry("c1")]},
        *({"M_v3": [_entry(f"c{ch}1")]} for ch in "*?[]{}()|^$\\+"),
        {"M_v3": _entry("c1")},
        {"M_v3": ["c1"]},
        {"M_v3": [{**_entry("c1"), "case_ids": "c1"}]},
        [],
    ],
)
def test_invalid_allow_output_diff_schema_exits_one_before_collecting(
    variants: Any, tmp_path: Path
) -> None:
    allow = _allow_file(tmp_path, variants)
    if isinstance(variants, list):
        allow.write_text(json.dumps(variants))
    stderr = io.StringIO()

    def boom(_: Path) -> Any:
        raise AssertionError("collect must not run")

    with contextlib.redirect_stderr(stderr):
        code = rc.main(["--verify", "--allow-output-diff", str(allow)], collect=boom)
    assert code == 1 and "allow-output-diff" in stderr.getvalue()


def test_allow_output_diff_rejects_extra_top_level_keys_bad_json_and_write(
    tmp_path: Path,
) -> None:
    extra = tmp_path / "extra.json"
    extra.write_text(json.dumps({"variants": {}, "other": 1}))
    broken = tmp_path / "broken.json"
    broken.write_text("{")
    good = _allow_file(tmp_path, {})
    for path in (extra, broken, tmp_path / "absent.json"):
        assert rc.load_allow_output_diff(path)[1]
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        code = rc.main(["--write", "--allow-output-diff", str(good)], collect=lambda _: None)
    assert code == 1 and "needs --verify" in stderr.getvalue()
