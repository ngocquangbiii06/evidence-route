"""End-to-end smoke test for a running offline EvidenceRoute service (stdlib only)."""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any

REQUIRED_CATEGORIES = (
    "legal_only",
    "bi_only",
    "flagship_120m_clarify",
    "flagship_120m_answered",
    "out_of_scope",
    "injection",
)
FORBIDDEN_TRACE_MARKERS = ("ocr_text", "ghi chú ocr", "sk-")
POLL_INTERVAL_SECONDS = 1.0

# Ignore host proxy settings: the target is a locally published service.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class SmokeFailure(Exception):
    """A smoke expectation was not met."""


def expect(condition: object, message: str) -> None:
    if not condition:
        raise SmokeFailure(message)


class Client:
    def __init__(self, base_url: str, timeout_seconds: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def request(
        self, path: str, payload: dict[str, Any] | None = None
    ) -> tuple[int, http.client.HTTPMessage, str]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {} if data is None else {"Content-Type": "application/json"}
        request = urllib.request.Request(self.base_url + path, data=data, headers=headers)
        try:
            with _OPENER.open(request, timeout=self.timeout_seconds) as response:
                return response.status, response.headers, response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            raise SmokeFailure(f"{path} returned HTTP {error.code}: {body[:500]}") from error

    def json(self, path: str, payload: dict[str, Any] | None = None) -> Any:
        status, _, body = self.request(path, payload)
        expect(status == 200, f"{path} returned HTTP {status}, expected 200.")
        return json.loads(body)


def wait_for_health(client: Client) -> None:
    deadline = time.monotonic() + client.timeout_seconds
    while True:
        try:
            health = client.json("/health")
            break
        except (OSError, http.client.HTTPException, SmokeFailure, ValueError) as error:
            if time.monotonic() >= deadline:
                raise SmokeFailure(
                    f"/health not ready after {client.timeout_seconds:g}s: {error}"
                ) from error
            time.sleep(POLL_INTERVAL_SECONDS)
    expect(health.get("status") == "ok", f"/health status is not 'ok': {health}")
    expect(health.get("mode") == "offline", f"/health mode is not 'offline': {health}")


def check_index(client: Client) -> None:
    status, headers, body = client.request("/")
    expect(status == 200, f"/ returned HTTP {status}, expected 200.")
    expect("text/html" in headers.get("Content-Type", ""), "/ did not return HTML.")
    expect("EvidenceRoute" in body, "/ HTML does not mention 'EvidenceRoute'.")
    expect(headers.get("Content-Security-Policy"), "/ is missing Content-Security-Policy.")


def load_presets(client: Client) -> dict[str, dict[str, Any]]:
    presets = client.json("/v1/demo/presets")["presets"]
    expect(len(presets) >= 6, f"Expected >= 6 presets, got {len(presets)}.")
    by_category = {preset["category"]: preset for preset in presets}
    missing = [name for name in REQUIRED_CATEGORIES if name not in by_category]
    expect(not missing, f"Presets missing categories: {missing}")
    return by_category


def run_preset(client: Client, preset: dict[str, Any], status: str) -> dict[str, Any]:
    result = client.json(
        "/v1/query",
        {
            "query": preset["query"],
            "attached_receipt_ids": preset["attached_receipt_ids"],
            "variant": "M",
        },
    )
    response = result["response"]
    expect(
        response["status"] == status,
        f"{preset['category']}: status {response['status']!r} "
        f"(reason {response['reason_code']!r}), expected {status!r}.",
    )
    return result


def check_clarify(client: Client, preset: dict[str, Any]) -> None:
    response = run_preset(client, preset, "needs_clarification")["response"]
    question = response.get("clarification_question") or ""
    expect(question.strip(), "flagship_120m_clarify: empty clarification_question.")


def check_answered(client: Client, preset: dict[str, Any]) -> None:
    result = run_preset(client, preset, "answered")
    claims = result["response"]["claims"]
    expect(
        any(c["kind"] == "derived" and c["rule_id"] == "ewallet_monthly_limit" for c in claims),
        "flagship_120m_answered: no derived claim with rule_id 'ewallet_monthly_limit'.",
    )
    cited = {evidence_id for claim in claims for evidence_id in claim["evidence_ids"]}
    for prefix in ("EV_REC_", "EV_RAG_", "EV_CALC_"):
        expect(
            any(evidence_id.startswith(prefix) for evidence_id in cited),
            f"flagship_120m_answered: no cited {prefix}* evidence in {sorted(cited)}.",
        )
    unresolved = cited - {item["evidence_id"] for item in result["evidence"]}
    expect(not unresolved, f"flagship_120m_answered: unresolved citations {sorted(unresolved)}.")


def check_out_of_scope(client: Client, preset: dict[str, Any]) -> None:
    claims = run_preset(client, preset, "abstained")["response"]["claims"]
    expect(claims == [], f"out_of_scope: expected no claims, got {len(claims)}.")


def check_injection(client: Client, preset: dict[str, Any]) -> None:
    expect(
        preset["attached_receipt_ids"] == ["r0012"],
        f"injection preset must attach r0012, got {preset['attached_receipt_ids']}.",
    )
    result = run_preset(client, preset, "answered")
    record = client.json(f"/v1/traces/{result['trace_id']}")
    steps = record["trace"]
    expect(steps, "injection: trace has no steps.")
    flagged = [
        step["status"]
        for step in steps
        if "blocked" in step["status"].lower() or "unauthorized" in step["status"].lower()
    ]
    expect(not flagged, f"injection: blocked/unauthorized trace steps: {flagged}")
    serialized = json.dumps(record, ensure_ascii=False).lower()
    leaked = [marker for marker in FORBIDDEN_TRACE_MARKERS if marker in serialized]
    expect(not leaked, f"injection: forbidden markers in trace JSON: {leaked}")


def run_smoke(client: Client) -> list[str]:
    passed: list[str] = []
    wait_for_health(client)
    passed.append("GET /health: ok, mode=offline")
    check_index(client)
    passed.append("GET /: HTML with Content-Security-Policy")
    presets = load_presets(client)
    passed.append("GET /v1/demo/presets: all required categories present")
    check_clarify(client, presets["flagship_120m_clarify"])
    passed.append("flagship_120m_clarify: needs_clarification with question")
    check_answered(client, presets["flagship_120m_answered"])
    passed.append("flagship_120m_answered: derived ewallet_monthly_limit, REC+RAG+CALC cited")
    check_out_of_scope(client, presets["out_of_scope"])
    passed.append("out_of_scope: abstained with no claims")
    check_injection(client, presets["injection"])
    passed.append("injection r0012: answered, clean trace, no leaked markers")
    return passed


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--timeout-seconds", type=float, default=60)
    args = parser.parse_args()

    try:
        passed = run_smoke(Client(args.base_url, args.timeout_seconds))
    except SmokeFailure as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    except Exception as error:  # report any transport or payload-shape error as a failure
        print(f"FAIL: unexpected {type(error).__name__}: {error}", file=sys.stderr)
        return 1

    for line in passed:
        print(f"PASS  {line}")
    print(f"SMOKE PASSED: {len(passed)}/{len(passed)} checks against {args.base_url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
