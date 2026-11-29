"""Multi-object slit-plate planning and native dither verification.

The planner works entirely on original (native) detector pixels:

* Each science target is checked inside a hand-drawn direct-imaging window with
  the same bright limit used by the *Native bright islands* tool.  A valid
  window is fully measured and contains exactly one bright connected island,
  whose intensity-weighted centroid is rounded to the nearest native pixel.
* The lamp-calibrated grating and band-limit filter give every lit spectrum the
  same detector rectangle.  Bounds are whole-pixel offsets from the target
  centre and include their boundary pixels.
* Two spectra that touch a common native pixel cannot share a plate, and a
  spectrum that falls off the detector cannot meet another spectrum either.
* Same-time comparison groups are kept on one plate when the night's plate
  budget allows it; otherwise the group is reported as time-split.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame
from .spatial import polygon_mask, polygon_vertices
from .values import InputError, integer, mapping, rounded, sequence, text_value, value_range


# ---------------------------------------------------------------------------
# Input parsing
# ---------------------------------------------------------------------------

def _bounds(payload):
    """Four inclusive whole-pixel offsets relative to the target centre."""
    box = sequence(payload, "Spectrum pixel bounds", 4, 4)
    left = integer(box[0], "Spectrum left column offset", -400, 400)
    top = integer(box[1], "Spectrum top row offset", -400, 400)
    right = integer(box[2], "Spectrum right column offset", -400, 400)
    bottom = integer(box[3], "Spectrum bottom row offset", -400, 400)
    if right < left or bottom < top:
        raise InputError("Spectrum bounds must order left <= right and top <= bottom.")
    return left, top, right, bottom


def _shift(payload):
    data = mapping(payload, "Detector shift")
    dx = integer(data.get("dither_x", 0), "Dither column offset", -400, 400)
    dy = integer(data.get("dither_y", 0), "Dither row offset", -400, 400)
    return dx, dy


def parse_targets(payload, frame, bounds):
    """Validate every science target on one direct-imaging frame."""
    rows = sequence(payload, "Science targets", 1, 60)
    light, valid = luminance_from_frame(frame)
    height, width = frame.shape
    targets = []
    seen = set()
    for index, item in enumerate(rows):
        data = mapping(item, "Science target")
        name = text_value(data.get("name", f"target-{index + 1}"), "Target name", 48)
        if name in seen:
            raise InputError(f"Target names must be unique; {name} is repeated.")
        seen.add(name)
        boundary = polygon_vertices(data.get("window"), frame.shape)
        window = polygon_mask(boundary, frame.shape)
        measured = window & valid
        missing = int((window & ~valid).sum())
        level = value_range(data.get("brightness_minimum", 0.60), "Original bright-point limit", 0.01, 0.98)
        above = measured & (light >= level)
        components, count = label(above)
        island_count = int(count)
        record = {
            "name": name,
            "window": boundary.tolist(),
            "window_pixels": int(window.sum()),
            "measured_pixels": int(measured.sum()),
            "missing_pixels": missing,
            "bright_islands": island_count,
            "brightness_minimum": rounded(level),
            "window_complete": missing == 0,
            "single_island": island_count == 1,
        }
        if not record["window_complete"]:
            record["status"] = "missing"
            record["reason"] = "The target window contains unmeasured detector pixels."
            targets.append(record)
            continue
        if island_count != 1:
            record["status"] = "rejected"
            record["reason"] = (
                "The target window has no bright island." if island_count == 0
                else f"The target window contains {island_count} bright islands; exactly one is required."
            )
            targets.append(record)
            continue
        island = components == 1
        weights = light[island]
        yy, xx = np.nonzero(island)
        # Intensity-weighted centroid of the original island, then nearest native pixel.
        cx = float(np.average(xx, weights=weights))
        cy = float(np.average(yy, weights=weights))
        anchor_x = int(np.rint(cx))
        anchor_y = int(np.rint(cy))
        if not (0 <= anchor_x < width and 0 <= anchor_y < height) or not valid[anchor_y, anchor_x]:
            record["status"] = "rejected"
            record["reason"] = "The island centroid does not round to a measured native pixel."
            targets.append(record)
            continue
        left, top, right, bottom = bounds
        x0, x1 = anchor_x + left, anchor_x + right
        y0, y1 = anchor_y + top, anchor_y + bottom
        inside = 0 <= x0 and x1 < width and 0 <= y0 and y1 < height
        record.update({
            "status": "ready",
            "centroid": [rounded(cx, 3), rounded(cy, 3)],
            "anchor": [anchor_x, anchor_y],
            "anchor_luminance": rounded(light[anchor_y, anchor_x], 6),
            "spectrum": [x0, y0, x1, y1],
            "spectrum_inside": bool(inside),
            "spectrum_pixels": int((x1 - x0 + 1) * (y1 - y0 + 1)),
        })
        if not inside:
            record["status"] = "off_detector"
            record["reason"] = "The calibrated spectrum rectangle reaches outside the detector."
        targets.append(record)
    return targets


def parse_groups(payload, names):
    """Same-time comparison groups referencing two targets each."""
    rows = sequence(payload, "Same-time groups", 0, 12)
    groups = []
    paired = set()
    for index, item in enumerate(rows):
        data = mapping(item, "Same-time group")
        label = text_value(data.get("name", f"group-{index + 1}"), "Group name", 48)
        members = sequence(data.get("targets"), f"{label} targets", 2, 2)
        members = [text_value(value, f"{label} target", 48) for value in members]
        for target in members:
            if target not in names:
                raise InputError(f"Group {label} references unknown target {target}.")
            if target in paired:
                raise InputError(f"Target {target} belongs to more than one same-time group.")
        paired.update(members)
        groups.append({"name": label, "targets": members})
    return groups


def parse_frame_shifts(payload):
    rows = sequence(payload, "Per-frame detector shifts", 1, 24)
    shifts = {}
    for item in rows:
        data = mapping(item, "Frame shift")
        frame_id = text_value(data.get("frame"), "Frame reference", 64)
        shifts[frame_id] = _shift(data)
    return shifts


# ---------------------------------------------------------------------------
# Geometry and plate assignment
# ---------------------------------------------------------------------------

def spectra_overlap(a, b):
    """Inclusive pixel rectangles; touching a shared pixel is a conflict."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0)


def build_conflicts(ready):
    """Conflict edges between spectra whose inclusive rectangles share a pixel.

    Targets whose spectrum falls off the detector are withheld from every plate
    upstream (they carry an ``off_detector`` status and never reach this graph),
    so an off-detector spectrum can never meet another spectrum on a plate.
    """
    edges = {row["name"]: set() for row in ready}
    for i, a in enumerate(ready):
        for b in ready[i + 1:]:
            if spectra_overlap(a["spectrum"], b["spectrum"]):
                edges[a["name"]].add(b["name"])
                edges[b["name"]].add(a["name"])
    return edges


def _merge_group_edges(edges, groups, active):
    """Same-time members share a plate only when their spectra do not conflict.

    Returns the union-find roots, target clusters and conflict edges between
    clusters.  Groups whose members conflict (or whose members are not active)
    stay unmerged and are reported as time-split by :func:`assign_plates`.
    """
    merged = {name: set(neighbours) for name, neighbours in edges.items()}
    roots = {name: name for name in edges}

    def find(node):
        while roots[node] != node:
            roots[node] = roots[roots[node]]
            node = roots[node]
        return node

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return ra
        roots[rb] = ra
        return ra

    for group in groups:
        members = [name for name in group["targets"] if name in active]
        if len(members) == 2 and members[1] not in edges[members[0]]:
            union(members[0], members[1])
    clusters = {}
    for name in merged:
        clusters.setdefault(find(name), set()).add(name)
    cluster_edges = {root: set() for root in clusters}
    for root, members in clusters.items():
        for name in members:
            cluster_edges[root].update(find(other) for other in merged[name] if find(other) != root)
    return roots, clusters, cluster_edges


def dsatur(edges):
    """DSATUR greedy graph colouring; returns label -> colour (0 based)."""
    colour = {}
    neighbour_colours = {name: set() for name in edges}
    remaining = set(edges)
    while remaining:
        def score(name):
            return (len(neighbour_colours[name]), len(edges[name]))
        chosen = max(remaining, key=score)
        used = neighbour_colours[chosen]
        pick = 0
        while pick in used:
            pick += 1
        colour[chosen] = pick
        remaining.remove(chosen)
        for neighbour in edges[chosen]:
            if neighbour in remaining:
                neighbour_colours[neighbour].add(pick)
    return colour


def assign_plates(ready, groups, plate_budget):
    """Assign each ready target to a plate, honouring same-time groups."""
    edges = build_conflicts(ready)
    active = {row["name"] for row in ready}
    roots, clusters, cluster_edges = _merge_group_edges(edges, groups, active)
    cluster_colour = dsatur(cluster_edges)
    # Remap colours to compact 1-based plate numbers, ordered by first use.
    ordered = {}
    for root, plate in sorted(cluster_colour.items(), key=lambda item: (item[1], sorted(clusters[item[0]])[0])):
        ordered.setdefault(plate, len(ordered) + 1)
    assignment = {}
    for name in active:
        assignment[name] = ordered[cluster_colour[roots[name]]]
    plates_needed = len(set(assignment.values()))

    # Which groups actually share a plate?
    group_status = []
    for group in groups:
        members = [name for name in group["targets"] if name in assignment]
        if len(members) == 2 and assignment[members[0]] == assignment[members[1]]:
            group_status.append({"name": group["name"], "targets": group["targets"], "same_plate": True,
                                 "plate": assignment[members[0]], "time_split": False})
        else:
            if len(members) < 2:
                reason = "A member target has no usable spectrum."
            elif members[1] in edges[members[0]]:
                reason = "The two spectra touch a shared native pixel, so they cannot share a plate."
            else:
                reason = "The plate budget cannot place both members together."
            group_status.append({"name": group["name"], "targets": group["targets"], "same_plate": False,
                                 "plate": None, "time_split": True, "reason": reason})

    fits = plates_needed <= plate_budget
    if not fits:
        # Keep the computed colours as evidence, but nothing is released to the night.
        return assignment, plates_needed, group_status, False
    return assignment, plates_needed, group_status, True


# ---------------------------------------------------------------------------
# Guide stars and dither verification
# ---------------------------------------------------------------------------

def _rectangle_around(point, radius, shape):
    x, y = point
    height, width = shape
    x0, x1 = max(0, x - radius), min(width - 1, x + radius)
    y0, y1 = max(0, y - radius), min(height - 1, y + radius)
    return x0, y0, x1, y1


def choose_guide(frame, occupied, level, search_radius=18, window_radius=3):
    """Pick a bright, isolated native star whose spectrum window stays clear."""
    light, valid = luminance_from_frame(frame)
    height, width = frame.shape
    blocked = np.zeros(frame.shape, dtype=bool)
    for x0, y0, x1, y1 in occupied:
        blocked[max(0, y0):min(height, y1 + 1), max(0, x0):min(width, x1 + 1)] = True
    bright = valid & (light >= level)
    components, count = label(bright)
    if not count:
        return None
    sizes = np.bincount(components.ravel())
    candidates = []
    for component in range(1, count + 1):
        island = components == component
        yy, xx = np.nonzero(island)
        cx = int(np.rint(np.average(xx, weights=light[island])))
        cy = int(np.rint(np.average(yy, weights=light[island])))
        x0, y0, x1, y1 = _rectangle_around((cx, cy), search_radius, frame.shape)
        local = components[y0:y1 + 1, x0:x1 + 1]
        isolated = set(np.unique(local)) - {0, component}
        window = _rectangle_around((cx, cy), window_radius, frame.shape)
        wx0, wy0, wx1, wy1 = window
        clear = not blocked[wy0:wy1 + 1, wx0:wx1 + 1].any()
        if not isolated and clear and valid[cy, cx]:
            candidates.append((float(light[cy, cx]), int(sizes[component]), cx, cy))
    if not candidates:
        return None
    strength, size, cx, cy = max(candidates)
    return {"x": cx, "y": cy, "luminance": rounded(strength, 6), "island_pixels": size,
            "window": list(_rectangle_around((cx, cy), window_radius, frame.shape))}


def shifted_point(point, shift):
    dx, dy = shift
    return [point[0] + dx, point[1] + dy]


def inside(point, shape):
    x, y = point
    height, width = shape
    return 0 <= x < width and 0 <= y < height


def native_read(frame, point, level):
    light, valid = luminance_from_frame(frame)
    x, y = point
    if not inside(point, frame.shape):
        return {"x": x, "y": y, "in_detector": False, "native": False,
                "luminance": None, "above_limit": None}
    native = bool(valid[y, x])
    return {"x": x, "y": y, "in_detector": True, "native": native,
            "luminance": rounded(light[y, x], 6) if native else None,
            "above_limit": bool(light[y, x] >= level) if native else None}


@dataclass
class PlateCheck:
    plate: int
    leaks: list = field(default_factory=list)
    misses: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    guide: dict = None
    guide_issue: str | None = None
    frame_checks: list = field(default_factory=list)
    ok: bool = True


def verify_plate(frame, frame_shift, level, assigned_targets, guide, all_targets, radius,
                 plate_number, other_assigned_names):
    """Check one plate on one dithered frame.

    Science targets carried by *other* plates are physically masked by those
    plates, so their light can never leak through this one and is not counted.

    * leaks: bright light at a shifted site that belongs to no science target
      carried by this plate (uncatalogued sources or a foreign plate's target
      whose light reaches an open slit of this plate)
    * misses: assigned targets whose shifted anchor is not above the bright limit
    * missing: shifted anchors that leave the detector or land on unsupported pixels
    """
    check = PlateCheck(plate=plate_number)
    assigned_names = {row["name"] for row in assigned_targets}
    # Bright sites belonging to science targets on other plates are masked out.
    masked_names = set(other_assigned_names)
    for row in all_targets:
        if row.get("status") not in ("ready", "off_detector") or "anchor" not in row:
            continue
        shifted = shifted_point(row["anchor"], frame_shift)
        reading = native_read(frame, shifted, level)
        entry = {"target": row["name"], "expected_xy": row["anchor"], "shifted_xy": shifted, **reading}
        if row["name"] in masked_names:
            continue
        if not reading["in_detector"] or not reading["native"]:
            if row["name"] in assigned_names:
                check.missing.append(entry)
            continue
        bright = bool(reading["above_limit"])
        if row["name"] in assigned_names and not bright:
            check.misses.append(entry)
    guide_shift = shifted_point([guide["x"], guide["y"]], frame_shift) if guide else None
    if guide is None:
        check.guide = None
        check.guide_issue = "No isolated guide star is available for this plate."
        check.ok = False
    else:
        guide_shift = shifted_point([guide["x"], guide["y"]], frame_shift)
        guide_read = native_read(frame, guide_shift, level)
        check.guide = {"guide_xy": [guide["x"], guide["y"]], "shifted_xy": guide_shift, **guide_read}
        if not guide_read["in_detector"]:
            check.guide_issue = "The guide star shifted outside the detector."
            check.ok = False
        elif not guide_read["native"]:
            check.guide_issue = "The shifted guide star lands on an unsupported detector pixel."
            check.ok = False
        elif not guide_read["above_limit"]:
            check.guide_issue = "The shifted guide star is below the original bright limit."
            check.ok = False
    if check.leaks or check.misses or check.missing:
        check.ok = False
    return check


def scan_foreign_leaks(frame, frame_shift, level, plate_spectrum, assigned_names, all_targets,
                       search_radius=12):
    """Scan the shifted spectrum rectangle for bright uncatalogued sources.

    Returns leak entries whose shifted site is not the anchor of a science
    target carried by this plate (i.e. genuine foreign light through the slit).
    """
    light, valid = luminance_from_frame(frame)
    height, width = frame.shape
    x0, y0, x1, y1 = plate_spectrum
    # Shift the rectangle into the dithered frame.
    sx0, sy0 = x0 + frame_shift[0], y0 + frame_shift[1]
    sx1, sy1 = x1 + frame_shift[0], y1 + frame_shift[1]
    cx0, cy0 = max(0, sx0), max(0, sy0)
    cx1, cy1 = min(width - 1, sx1), min(height - 1, sy1)
    if cx0 > cx1 or cy0 > cy1:
        return []
    region = np.zeros(frame.shape, dtype=bool)
    region[cy0:cy1 + 1, cx0:cx1 + 1] = True
    bright = region & valid & (light >= level)
    components, count = label(bright)
    leaks = []
    assigned_shifted = set()
    for row in all_targets:
        if row.get("name") in assigned_names and "anchor" in row:
            sx, sy = shifted_point(row["anchor"], frame_shift)
            assigned_shifted.add((sx, sy))
    for component in range(1, count + 1):
        island = components == component
        yy, xx = np.nonzero(island)
        cx = int(np.rint(np.average(xx, weights=light[island])))
        cy = int(np.rint(np.average(yy, weights=light[island])))
        if (cx, cy) in assigned_shifted:
            continue  # light from this plate's own science target
        reading = native_read(frame, [cx, cy], level)
        leaks.append({"target": f"foreign-{cx}-{cy}", "expected_xy": None,
                      "shifted_xy": [cx, cy], **reading})
    return leaks
