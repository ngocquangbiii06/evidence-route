import argparse
from collections.abc import Sequence
from pathlib import Path

from evidence_route.audit.chain import verify_audit_chain
from evidence_route.audit.models import AuditVerificationReport


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evidence_route.audit")
    verify = parser.add_subparsers(required=True).add_parser("verify", help="Check the audit log.")
    verify.add_argument("path", type=Path)
    verify.add_argument("--min-entries", type=int, default=0)
    verify.add_argument("--expected-head-hash", dest="head")
    verify.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.path.is_file():
        report = verify_audit_chain(
            args.path, min_entries=args.min_entries, expected_head_hash=args.head
        )
    else:
        report = AuditVerificationReport(valid=False, entry_count=0, error_code="file_not_found")
    summary = f"Audit chain invalid ({report.error_code})"
    if report.valid:
        summary = f"Audit chain valid ({report.entry_count} entries, head {report.head_hash})"
    print(report.model_dump_json() if args.json else summary)
    return 0 if report.valid else 1
