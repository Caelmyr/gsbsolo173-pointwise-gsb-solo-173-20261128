"""Flask-facing helpers tying eclipse campaigns to stored captures."""

from .campaign import finding_payload, make_schedule, parse_config, save_finding, verify_campaign
from ..values import mapping


def _frame_lookup(store, payload):
    """Resolve every ``frame_id`` mentioned in the document to a detector frame."""

    ids = set()

    def collect(record):
        if isinstance(record, dict) and record.get("frame_id") is not None:
            ids.add(str(record["frame_id"]))

    template = payload.get("template")
    if isinstance(template, dict):
        collect(template)
    for name in ("history", "returned"):
        for record in payload.get(name, []) or []:
            collect(mapping(record, name))

    lookup = {}
    for frame_id in ids:
        handle = store.find_capture(frame_id)
        lookup[frame_id] = store.load_frame(handle)
    return lookup or None


def schedule_campaign(store, workspace_id, payload, *, save=False):
    store.find_workspace(workspace_id)
    frame_lookup = _frame_lookup(store, payload)
    report = make_schedule(payload, frame_lookup)
    if save and report.get("decision") == "schedule":
        config = parse_config(payload)
        finding = finding_payload(
            report,
            payload.get("apertures"),
            config,
            report["low_limit_ratio"],
            report["template_ratio"],
        )
        target = save_finding(store.root / "eclipse", finding)
        report["finding_path"] = str(target)
    return report


def verify_campaign_capture(store, workspace_id, payload):
    store.find_workspace(workspace_id)
    frame_lookup = _frame_lookup(store, payload)
    return verify_campaign(payload, frame_lookup)
