"""Command-line entry points for eclipse scheduling and verification.

The program only schedules and verifies: ``schedule`` builds the make-up
card and can persist the finding, ``verify`` reduces returned exposures and
decides whether a guaranteed low-state booking exists.  Inputs and outputs
are JSON documents so the same logic serves the web workbench.
"""

import argparse
import json
from pathlib import Path

from .campaign import make_schedule, save_finding, verify_campaign, finding_payload, parse_config
from ..frame import from_upload
from ..values import InputError


def load_json(path):
    with open(path, "r", encoding="utf-8") as stream:
        return json.load(stream)


def _load_image_frame(record):
    from io import BytesIO

    photo = Path(record["path"]).read_bytes()
    support = None
    if record.get("support_path"):
        support = BytesIO(Path(record["support_path"]).read_bytes())
    metadata = record.get("metadata", {})
    return from_upload(BytesIO(photo), metadata, support_upload=support)


def build_frame_lookup(payload):
    frames = payload.get("frames")
    if not frames:
        return None
    lookup = {}
    for record in frames:
        frame_id = str(record["id"])
        lookup[frame_id] = _load_image_frame(record)
    return lookup


def _attach_finding_path(report, finding_path):
    report["finding_path"] = str(finding_path)
    return report


def run_schedule(args):
    payload = load_json(args.input)
    frame_lookup = build_frame_lookup(payload)
    report = make_schedule(payload, frame_lookup)
    if args.save and report.get("decision") == "schedule":
        config = parse_config(payload)
        finding = finding_payload(
            report,
            payload.get("apertures"),
            config,
            report["low_limit_ratio"],
            report["template_ratio"],
        )
        target = save_finding(args.data_dir, finding)
        _attach_finding_path(report, target)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def run_verify(args):
    payload = load_json(args.input)
    if args.finding:
        payload.setdefault("finding", load_json(args.finding))
    frame_lookup = build_frame_lookup(payload)
    report = verify_campaign(payload, frame_lookup)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="nightwitness-eclipse",
                                     description="Eclipsing-star make-up scheduling and verification")
    sub = parser.add_subparsers(dest="command", required=True)

    scheduler = sub.add_parser("schedule", help="Read history and choose the make-up card")
    scheduler.add_argument("input", help="JSON campaign document")
    scheduler.add_argument("--save", action="store_true", help="Persist the chosen finding")
    scheduler.add_argument("--data-dir", default="data", help="Directory for saved findings")
    scheduler.set_defaults(func=run_schedule)

    verifier = sub.add_parser("verify", help="Reduce returned exposures and decide the next booking")
    verifier.add_argument("input", help="JSON verification document")
    verifier.add_argument("--finding", help="Saved finding JSON with the planned slots")
    verifier.set_defaults(func=run_verify)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except InputError as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
