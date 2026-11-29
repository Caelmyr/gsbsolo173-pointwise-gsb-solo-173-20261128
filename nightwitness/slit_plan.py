"""Slit-plate planning operation and per-plate native dither verification."""

import numpy as np

from . import slit
from .colour import luminance_from_frame
from .values import InputError, integer, mapping, rounded, sequence, value_range


def plan_slits(frames, handles, params):
    """Build the full opening plan across the night's direct-imaging frames."""
    data = mapping(params, "Slit plan parameters")
    plate_budget = integer(data.get("plate_budget", len(frames)), "Available plates", 1, 24)
    level = value_range(data.get("brightness_minimum", 0.60), "Original bright-point limit", 0.01, 0.98)
    bounds = slit._bounds(data.get("spectrum_bounds"))
    guide_radius = integer(data.get("guide_window_radius", 3), "Guide window radius", 1, 20)

    handle_ids = [handle.id for handle in handles]
    direct_ref = data.get("direct_frame", 0)
    if isinstance(direct_ref, str):
        if direct_ref not in handle_ids:
            raise InputError("The direct-imaging frame must be one of the selected captures.")
        direct_index = handle_ids.index(direct_ref)
    else:
        direct_index = integer(direct_ref, "Direct-imaging frame index", 0, len(frames) - 1)
    direct_frame = frames[direct_index]
    targets = slit.parse_targets(data.get("targets"), direct_frame, bounds)
    names = {row["name"] for row in targets}
    groups = slit.parse_groups(data.get("groups", []), names)

    shift_rows = sequence(data.get("frame_shifts"), "Per-frame detector shifts", 1, 24)
    shifts = slit.parse_frame_shifts(shift_rows)
    for frame_id in shifts:
        if frame_id not in handle_ids:
            raise InputError(f"Frame shift references unknown capture {frame_id}.")
    missing_shifts = [handle.measurement.name for handle in handles if handle.id not in shifts]
    if missing_shifts:
        raise InputError("Provide a detector shift for every selected frame; missing: "
                         + ", ".join(missing_shifts))

    ready = [row for row in targets if row["status"] == "ready"]
    blocked = [row for row in targets if row["status"] != "ready"]
    assignment, plates_needed, group_status, fits = slit.assign_plates(ready, groups, plate_budget)

    plates = []
    released = fits
    for plate_no in sorted(set(assignment.values())):
        members = [row for row in ready if assignment[row["name"]] == plate_no]
        occupied = [row["spectrum"] for row in members]
        guide = slit.choose_guide(direct_frame, occupied, level, window_radius=guide_radius)
        if guide is None:
            released = False
        plates.append({
            "plate": plate_no,
            "targets": [row["name"] for row in members],
            "anchors": {row["name"]: row["anchor"] for row in members},
            "spectra": {row["name"]: row["spectrum"] for row in members},
            "guide": guide,
        })

    # Per-frame native dither verification for every plate.
    frame_checks = []
    all_assigned = {name for name in assignment}
    for frame, handle in zip(frames, handles):
        shift = shifts.get(handle.id, (0, 0))
        per_plate = []
        for plate in plates:
            members = [row for row in ready if row["name"] in plate["targets"]]
            member_names = set(plate["targets"])
            other_assigned = all_assigned - member_names
            check = slit.verify_plate(frame, shift, level, members, plate["guide"], targets,
                                      guide_radius, plate["plate"], other_assigned)
            # Geometry-based scan for foreign bright light inside the shifted slit rectangle.
            for spectrum in plate["spectra"].values():
                check.leaks.extend(slit.scan_foreign_leaks(
                    frame, shift, level, spectrum, member_names, targets))
            if check.leaks or plate["guide"] is None:
                check.ok = False
            payload = {
                "plate": plate["plate"], "ok": check.ok,
                "guide": check.guide, "guide_issue": check.guide_issue,
                "leaks": check.leaks, "misses": check.misses, "missing": check.missing,
            }
            if not check.ok:
                released = False
            per_plate.append(payload)
        frame_checks.append({"frame": handle.id, "frame_name": handle.measurement.name,
                             "shift": list(shift), "plates": per_plate})

    decision = {
        "usable": bool(released),
        "reason": None if released else (
            f"The plan needs {plates_needed} plates but only {plate_budget} are scheduled."
            if not fits else "One or more plates failed native dither verification or lack a guide star."
        ),
    }

    report = {
        "title": "Slit plate opening plan",
        "decision": decision,
        "statistics": {
            "targets_total": len(targets),
            "targets_ready": len(ready),
            "targets_blocked": len(blocked),
            "plates_needed": plates_needed,
            "plate_budget": plate_budget,
            "plates_released": len(plates) if released else 0,
            "all_plates_verified": bool(released),
        },
        "bounds": list(bounds),
        "brightness_minimum": rounded(level),
        "direct_frame": handle_ids[direct_index],
        "targets": targets,
        "blocked_targets": [
            {"name": row["name"], "status": row["status"], "reason": row.get("reason", "")}
            for row in blocked
        ],
        "groups": group_status,
        "plates": plates,
        "frame_checks": frame_checks,
        "time_split_groups": [row["name"] for row in group_status if row["time_split"]],
        "legend": "Native-pixel slit plan: one bright island per window, inclusive spectrum rectangles, "
                  "conflict-free plates and per-frame dither leak, miss and missing-measurement checks.",
    }

    # Image-sized planes for the saved finding, drawn on the direct-imaging frame.
    shape = direct_frame.shape
    light, valid = luminance_from_frame(direct_frame)
    selection = np.zeros(shape, dtype=bool)
    guide_mask = np.zeros(shape, dtype=bool)
    uncertain = np.zeros(shape, dtype=bool)
    gaps = np.zeros(shape, dtype=bool)
    for plate in plates:
        for spectrum in plate["spectra"].values():
            x0, y0, x1, y1 = spectrum
            selection[max(0, y0):min(shape[0], y1 + 1), max(0, x0):min(shape[1], x1 + 1)] = True
        if plate["guide"]:
            gx, gy = plate["guide"]["x"], plate["guide"]["y"]
            guide_mask[max(0, gy - guide_radius):min(shape[0], gy + guide_radius + 1),
                       max(0, gx - guide_radius):min(shape[1], gx + guide_radius + 1)] = True
    for row in blocked:
        if row["status"] == "missing":
            gaps |= _window_mask(row.get("window"), shape)
        else:
            uncertain |= _window_mask(row.get("window"), shape)
    observed = valid
    arrays = {
        "main": np.where(observed, light, np.nan),
        "support": observed,
        "selection": selection,
        "guide": guide_mask,
        "uncertain": uncertain,
        "gaps": gaps,
    }
    return report, arrays


def _window_mask(boundary, shape):
    if not boundary:
        return np.zeros(shape, dtype=bool)
    from .spatial import polygon_mask
    return polygon_mask(np.asarray(boundary, dtype=float), shape)
