"""Separate faint sky light from a fixed per-column detector dark floor.

Two equal exposures share one detector grid.  The same piece of sky is displaced
by a known, whole-column offset between them.  Every native reading is treated as
an exact, non-negative linear code::

    reading(sky position, detector column) = sky(sky position) + dark(column)

The sky light varies with the scene position, while the dark floor is fixed to
the detector column and stays identical in both exposures.  Only readings whose
sky position and detector column both lie inside the original frame, and whose
detector support is actually measured, produce an equation.  Missing readings
add no equation and are never replaced by smoothing or neighbouring zeros.

Each connected chain of equations has one undetermined constant, so the data
usually cannot separate sky and dark exactly.  The whole feasible interval is
retained per column instead of borrowing a zero from a disconnected neighbour;
the adopted subtraction is one explicitly named point inside that interval.
"""

from dataclasses import dataclass

import numpy as np

from .colour import linear_codes_from_frame
from .dither import same_detector
from .spatial import image_points
from .values import InputError, integer, member, rounded, sequence, value_range

POLICIES = ("sky-protective", "midpoint", "dark-complete")
EPSILON = 1e-9


def row_window(frame, params):
    """Resolve the marked native row strip from two end points."""
    height, width = frame.shape
    points = params.get("points")
    if points is None:
        points = [[width * 0.21, height * 0.55], [width * 0.75, height * 0.55]]
    ends = np.rint(image_points(points, frame.shape, "Marked detector row", 2, 2)).astype(int)
    rows = sorted({int(y) for x, y in ends})
    if len(rows) != 1:
        raise InputError("Mark two positions on one native detector row.")
    y = rows[0]
    start, stop = sorted(int(x) for x, y in ends)
    if start == stop:
        raise InputError("Mark two distinct columns on the detector row.")
    return y, start, stop


def shift_columns(params):
    shift = integer(params.get("sky_shift_x", 1), "Sky displacement in detector columns", 1, 100)
    return shift


def subtraction_policy(params):
    return member(params.get("subtraction_policy", "midpoint"), POLICIES, "Adopted dark subtraction policy")


@dataclass(frozen=True)
class Equation:
    sky_index: int
    dark_column: int
    value: float
    frame: str
    x: int
    y: int


def collect_equations(first, second, params):
    same_detector(first, second)
    y, start, stop = row_window(first, params)
    shift = shift_columns(params)
    light_a, valid_a = linear_codes_from_frame(first)
    light_b, valid_b = linear_codes_from_frame(second)
    height, width = first.shape
    equations = []
    observed = np.zeros(first.shape, dtype=bool)
    requested = np.zeros(first.shape, dtype=bool)
    for x in range(start, stop + 1):
        # First exposure: sky position index x read on detector column x.
        requested[y, x] = True
        if valid_a[y, x]:
            equations.append(Equation(x, x, float(light_a[y, x]), "first", x, y))
            observed[y, x] = True
        # Second exposure: the same sky moved right by ``shift`` columns, so sky
        # position x now lands on detector column x + shift; both must stay in frame.
        moved = x + shift
        if 0 <= moved < width and valid_b[y, moved]:
            equations.append(Equation(x, moved, float(light_b[y, moved]), "second", moved, y))
            observed[y, moved] = True
    if not equations:
        raise InputError("The marked row contains no supported original readings.")
    return equations, y, start, stop, shift, requested, observed


def solve_components(equations):
    """Build the bipartite sky/dark graph and solve each connected component.

    Nodes carry a signed coefficient ``a`` and offset ``c`` so that their value
    is ``a * t + c`` for the component's free constant ``t``.  Non-negativity of
    every observed node bounds ``t``; nothing is assumed about unobserved nodes.
    Readings are linear integer codes rendered through the image colour space, so
    tiny round-trip deviations are accepted rather than read as contradictions.
    """
    tolerance = 1e-5 * max(1.0, max(edge.value for edge in equations))
    sky_nodes = sorted({edge.sky_index for edge in equations})
    dark_nodes = sorted({edge.dark_column for edge in equations})
    sky_index = {node: i for i, node in enumerate(sky_nodes)}
    dark_index = {node: i for i, node in enumerate(dark_nodes)}
    adjacency = [[] for _ in range(len(sky_nodes) + len(dark_nodes))]
    for edge in equations:
        source = sky_index[edge.sky_index]
        target = len(sky_nodes) + dark_index[edge.dark_column]
        adjacency[source].append((target, edge.value))
        adjacency[target].append((source, edge.value))

    component_of = [-1] * len(adjacency)
    coefficient = [0.0] * len(adjacency)
    constant = [0.0] * len(adjacency)
    lower, upper = [], []
    conflicts = []
    component_id = 0
    for root in range(len(adjacency)):
        if component_of[root] != -1:
            continue
        component_of[root] = component_id
        # Root dark/sky node defines t directly: value = t.
        coefficient[root], constant[root] = 1.0, 0.0
        queue = [root]
        head = 0
        while head < len(queue):
            node = queue[head]
            head += 1
            for neighbour, reading in adjacency[node]:
                # value(node) + value(neighbour) = reading.
                new_a = -coefficient[node]
                new_c = reading - constant[node]
                if component_of[neighbour] == -1:
                    component_of[neighbour] = component_id
                    coefficient[neighbour], constant[neighbour] = new_a, new_c
                    queue.append(neighbour)
                else:
                    residual = abs(coefficient[neighbour] - new_a) + abs(constant[neighbour] - new_c)
                    if residual > tolerance:
                        conflicts.append({"component": component_id, "node": int(neighbour),
                                          "residual": rounded(residual, 8)})
        # Every observed node must stay non-negative; cycles contribute their
        # own constraints, so bounds are gathered after the whole component is known.
        floor, ceiling = 0.0, np.inf
        floor_node = ceiling_node = None
        for node in queue:
            a, c = coefficient[node], constant[node]
            if a > 0 and -c > floor:
                floor, floor_node = -c, node
            elif a < 0 and c < ceiling:
                ceiling, ceiling_node = c, node
        if floor > ceiling + tolerance:
            conflicts.append({"component": component_id, "lower": rounded(floor, 8),
                              "upper": rounded(ceiling, 8),
                              "floor_node": floor_node, "ceiling_node": ceiling_node})
        lower.append(min(floor, ceiling))
        upper.append(max(floor, ceiling))
        component_id += 1
    return {
        "sky_nodes": sky_nodes, "dark_nodes": dark_nodes, "component_of": component_of,
        "coefficient": coefficient, "constant": constant, "lower": lower, "upper": upper,
        "conflicts": conflicts, "sky_index": sky_index, "dark_index": dark_index,
        "component_count": component_id,
    }


def node_interval(solution, node):
    component = solution["component_of"][node]
    a, c = solution["coefficient"][node], solution["constant"][node]
    floor, ceiling = solution["lower"][component], solution["upper"][component]
    if a >= 0:
        return a * floor + c, a * ceiling + c, component
    # A negative coefficient reverses the orientation of the t interval.
    return a * ceiling + c, a * floor + c, component


def node_label(solution, node):
    """Turn an internal graph node index into a sky position or detector column."""
    sky_count = len(solution["sky_nodes"])
    if node is None:
        return None
    if node < sky_count:
        return f"sky position column {solution['sky_nodes'][node]}"
    return f"detector column {solution['dark_nodes'][node - sky_count]}"


def describe_conflicts(solution):
    details = []
    for conflict in solution["conflicts"][:4]:
        if "floor_node" in conflict:
            details.append(
                f"component {conflict['component']}: non-negativity of {node_label(solution, conflict['floor_node'])} "
                f"requires at least {conflict['lower']:.4g}, but {node_label(solution, conflict['ceiling_node'])} "
                f"allows at most {conflict['upper']:.4g}")
        else:
            details.append(f"component {conflict.get('component')}: readings disagree by {conflict.get('residual'):.4g} "
                           f"at {node_label(solution, conflict.get('node'))}")
    return "; ".join(details)


def adopted_dark(value_min, value_max, policy):
    if policy == "sky-protective":
        return value_min
    if policy == "dark-complete":
        return value_max
    return (value_min + value_max) / 2.0


def sky_separation(first, second, params):
    """Per-column dark subtraction with explicit, evidence-bounded ambiguity."""
    policy = subtraction_policy(params)
    equations, row, start, stop, shift, requested, observed = collect_equations(first, second, params)
    solution = solve_components(equations)
    if solution["conflicts"]:
        raise InputError("The original readings cannot all satisfy sky + fixed dark, so no subtraction is forced. "
                         + describe_conflicts(solution))

    height, width = first.shape
    dark_min = np.full(width, np.nan)
    dark_max = np.full(width, np.nan)
    dark_adopted = np.full(width, np.nan)
    sky_adopted = np.full(width, np.nan)

    dark_roots = len(solution["sky_nodes"])
    columns = []
    for column in solution["dark_nodes"]:
        node = dark_roots + solution["dark_index"][column]
        d_min, d_max, component = node_interval(solution, node)
        d_min, d_max = max(0.0, d_min), max(d_min, d_max)
        chosen = adopted_dark(d_min, d_max, policy)
        dark_min[column], dark_max[column], dark_adopted[column] = d_min, d_max, chosen
        edges = [edge for edge in equations if edge.dark_column == column]
        columns.append({
            "detector_column": int(column), "component": int(component), "equations": len(edges),
            "dark_subtracted": rounded(chosen, 6),
            "dark_remaining_possible": rounded(d_max - chosen, 6),
            "sky_removed_possible": rounded(chosen - d_min, 6),
            "dark_floor_lowest": rounded(d_min, 6), "dark_floor_highest": rounded(d_max, 6),
            "first_reading": next((rounded(edge.value, 6) for edge in edges if edge.frame == "first"), None),
            "second_reading": next((rounded(edge.value, 6) for edge in edges if edge.frame == "second"), None),
        })

    # Sky positions bound the light left behind after the adopted subtraction.
    sites = []
    for position in solution["sky_nodes"]:
        node = solution["sky_index"][position]
        s_min, s_max, component = node_interval(solution, node)
        s_min, s_max = max(0.0, s_min), max(s_min, s_max)
        if policy == "sky-protective":
            chosen_sky = s_max
        elif policy == "dark-complete":
            chosen_sky = s_min
        else:
            chosen_sky = (s_min + s_max) / 2.0
        sky_adopted[position] = chosen_sky
        edges = [edge for edge in equations if edge.sky_index == position]
        sites.append({
            "sky_position_column": int(position), "component": int(component),
            "sky_kept": rounded(chosen_sky, 6), "sky_lowest": rounded(s_min, 6),
            "sky_highest": rounded(s_max, 6),
            "first_detector_column": next((edge.x for edge in edges if edge.frame == "first"), None),
            "second_detector_column": next((edge.x for edge in edges if edge.frame == "second"), None),
            "first_reading": next((rounded(edge.value, 6) for edge in edges if edge.frame == "first"), None),
            "second_reading": next((rounded(edge.value, 6) for edge in edges if edge.frame == "second"), None),
        })

    # One detector cell can observe different sky positions in the two exposures.
    # The ledger plane keeps the first-exposure recovered sky where that reading
    # exists, otherwise the sky recovered from the shifted second exposure.
    cell_sky = {}
    for edge in equations:
        value = sky_adopted[edge.sky_index]
        if edge.frame == "first" or (edge.x, edge.y) not in cell_sky:
            cell_sky[(edge.x, edge.y)] = value
    main = np.full(first.shape, np.nan)
    for (x, y_cell), value in cell_sky.items():
        main[y_cell, x] = value
    gap = requested & ~observed
    uncertain = np.zeros(first.shape, dtype=bool)
    uncertain[row, [column for column in solution["dark_nodes"]
                    if dark_max[column] - dark_min[column] > EPSILON]] = True

    report = {
        "title": "Sky background column dark separation",
        "annotation": [[start, row], [stop, row]],
        "statistics": {
            "marked_row": int(row), "first_marked_column": int(start), "last_marked_column": int(stop),
            "sky_shift_columns": int(shift), "equations_used": int(len(equations)),
            "native_detector_sites": int(observed.sum()),
            "detector_columns_adopted": int(len(solution["dark_nodes"])),
            "sky_positions_adopted": int(len(solution["sky_nodes"])),
            "evidence_components": int(solution["component_count"]),
            "columns_with_undetermined_dark": int(np.count_nonzero(uncertain[row])),
            "missing_native_readings": int(gap.sum()),
            "subtraction_policy": policy,
        },
        "column_dark": columns,
        "sky_sites": sites,
        "guidance": {
            "grid": list(first.shape), "orientation": first.metadata.orientation,
            "scale_mm": first.metadata.mm_per_pixel, "row": int(row),
            "start_column": int(start), "stop_column": int(stop), "sky_shift_x": int(shift),
            "subtraction_policy": policy, "operation": "sky-dark-separation",
            "column_dark": columns,
        },
        "legend": ("Each adopted detector column subtracts a fixed dark from original linear readings only. "
                   "dark_remaining_possible is dark that the two originals cannot prove absent; "
                   "sky_removed_possible is sky light the subtraction may have removed. "
                   "Disconnected evidence keeps its own interval and never borrows a neighbouring zero."),
    }
    arrays = {
        "main": main, "support": observed, "selection": uncertain, "uncertain": uncertain,
        "gaps": gap, "path": observed,
        "dark_floor": np.broadcast_to(dark_adopted, (height, width)).copy(),
        "dark_lowest": np.broadcast_to(dark_min, (height, width)).copy(),
        "dark_highest": np.broadcast_to(dark_max, (height, width)).copy(),
    }
    return report, arrays


def dark_repeat(dark_frame, params):
    """Check a later shutter-closed dark frame against every adopted column."""
    saved = params.get("separation_finding")
    if not isinstance(saved, dict) or saved.get("operation") != "sky-dark-separation":
        raise InputError("Choose a saved Sky background column dark separation finding.")
    if saved.get("grid") != list(dark_frame.shape) or saved.get("orientation") != dark_frame.metadata.orientation:
        raise InputError("Use the detector grid used to save the column dark separation.")
    row = integer(saved.get("row"), "Saved marked row", 0, dark_frame.shape[0] - 1)
    start = integer(saved.get("start_column"), "Saved start column", 0, dark_frame.shape[1] - 1)
    stop = integer(saved.get("stop_column"), "Saved stop column", start, dark_frame.shape[1] - 1)
    shift = integer(saved.get("sky_shift_x"), "Saved sky displacement", 1, 100)
    policy = member(saved.get("subtraction_policy", "midpoint"), POLICIES, "Saved subtraction policy")
    tolerance = value_range(params.get("dark_tolerance", 0.0), "Dark agreement tolerance", 0.0, 255.0)

    light, valid = linear_codes_from_frame(dark_frame)
    height, width = dark_frame.shape
    adopted = sequence(saved.get("column_dark", []), "Saved per-column dark values", 1, width)
    checks, supported = [], np.zeros(dark_frame.shape, dtype=bool)
    conflicts, pending = 0, 0
    main = np.full(dark_frame.shape, np.nan)
    mismatch = np.zeros(dark_frame.shape, dtype=bool)
    missing = np.zeros(dark_frame.shape, dtype=bool)
    for entry in adopted:
        column = integer(entry.get("detector_column"), "Adopted detector column", 0, width - 1)
        low = value_range(entry.get("dark_floor_lowest"), "Saved dark lower bound", 0.0, 255.0)
        high = value_range(entry.get("dark_floor_highest"), "Saved dark upper bound", low, 255.0)
        if not valid[row, column]:
            pending += 1
            missing[row, column] = True
            checks.append({"detector_column": int(column), "status": "pending",
                           "dark_reading": None, "saved_lowest": rounded(low, 6),
                           "saved_highest": rounded(high, 6), "difference": None})
            continue
        reading = float(light[row, column])
        supported[row, column] = True
        main[row, column] = reading
        inside = low - tolerance <= reading <= high + tolerance
        difference = min(abs(reading - low), abs(reading - high)) if not inside else 0.0
        if not inside:
            conflicts += 1
            mismatch[row, column] = True
        checks.append({
            "detector_column": int(column), "status": "matches" if inside else "conflict",
            "dark_reading": rounded(reading, 6), "saved_lowest": rounded(low, 6),
            "saved_highest": rounded(high, 6),
            "difference": rounded(reading - float(entry.get("dark_subtracted", reading)), 6),
            "outside_interval": rounded(difference, 6),
        })

    verified = conflicts == 0 and pending == 0 and len(checks) >= 1
    reason = ("Every adopted detector column has a dark reading inside its evidence interval."
              if verified else
              (f"{conflicts} adopted column(s) disagree with the dark frame; {pending} column(s) still lack a required reading."
               if conflicts else f"{pending} adopted column(s) still lack a required dark reading; verification is pending."))
    report = {
        "title": "Sky background dark repeat check",
        "annotation": [[start, row], [stop, row]],
        "statistics": {
            "adopted_columns": len(checks), "columns_measured": int(supported[row].sum()),
            "conflicting_columns": conflicts, "pending_columns": pending,
            "dark_tolerance": rounded(tolerance, 6), "all_adopted_columns_match": bool(verified),
        },
        "decision": {"usable": bool(verified), "reason": reason,
                     "pending_evidence": pending, "conflicts": conflicts},
        "column_checks": checks,
        "legend": ("A shutter-closed dark reading is compared with the feasible dark interval saved for each column. "
                   "Conflicts name the column; missing required readings leave verification pending instead of failing it."),
    }
    arrays = {
        "main": main, "support": supported, "selection": mismatch, "uncertain": missing,
        "gaps": missing, "path": supported,
    }
    return report, arrays
