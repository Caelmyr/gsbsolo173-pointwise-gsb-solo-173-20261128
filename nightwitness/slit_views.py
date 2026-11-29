"""Per-plate direct-imaging views with slit rectangles and guide windows."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .render import checker_raw, png_bytes


SLIT_COLOUR = (255, 214, 92)
GUIDE_COLOUR = (120, 235, 170)
BLOCKED_COLOUR = (235, 120, 120)
TEXT_COLOUR = (240, 244, 246)


def _draw_rectangle(draw, box, colour, width=2):
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], outline=colour, width=width)


def plate_view(frame, plate, scale=2):
    """Direct imaging photo for one plate with its slits and guide star marked."""
    base = checker_raw(frame.rgb, frame.valid)
    image = Image.fromarray(base).resize((base.shape[1] * scale, base.shape[0] * scale),
                                         Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    for name, box in plate["spectra"].items():
        x0, y0, x1, y1 = [value * scale for value in box]
        _draw_rectangle(draw, [x0, y0, x1 + scale - 1, y1 + scale - 1], SLIT_COLOUR, max(1, scale))
        anchor = plate["anchors"][name]
        ax, ay = anchor[0] * scale, anchor[1] * scale
        draw.ellipse([ax - 3, ay - 3, ax + 3, ay + 3], outline=SLIT_COLOUR, width=1)
        draw.text((x0, max(0, y0 - 13)), name[:24], fill=TEXT_COLOUR, font=font)
    guide = plate.get("guide")
    if guide:
        gx, gy = guide["x"] * scale, guide["y"] * scale
        r = 4 * scale
        draw.ellipse([gx - r, gy - r, gx + r, gy + r], outline=GUIDE_COLOUR, width=max(2, scale))
        draw.line([gx - r - 3, gy, gx + r + 3, gy], fill=GUIDE_COLOUR, width=1)
        draw.line([gx, gy - r - 3, gx, gy + r + 3], fill=GUIDE_COLOUR, width=1)
        draw.text((gx + r + 3, gy - 6), "guide", fill=GUIDE_COLOUR, font=font)
    banner = Image.new("RGB", (image.width, 26), (18, 26, 32))
    banner_draw = ImageDraw.Draw(banner)
    banner_draw.text((8, 7), f"Plate {plate['plate']} · {len(plate['targets'])} slits · "
                     f"{frame.metadata.name[:48]}", fill=TEXT_COLOUR, font=font)
    composed = Image.new("RGB", (image.width, image.height + 26), (12, 16, 20))
    composed.paste(banner, (0, 0))
    composed.paste(image, (0, 26))
    return png_bytes(np.asarray(composed))


def verification_view(frame, plate_check, plate_meta, level, scale=2):
    """Mark the dithered frame with leak / miss / missing witnesses for a plate."""
    base = checker_raw(frame.rgb, frame.valid)
    image = Image.fromarray(base).resize((base.shape[1] * scale, base.shape[0] * scale),
                                         Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    def mark(entry, colour, tag):
        x, y = entry["shifted_xy"]
        x, y = x * scale, y * scale
        r = 5
        draw.ellipse([x - r, y - r, x + r, y + r], outline=colour, width=2)
        draw.text((x + r + 2, y - 6), f"{tag} {entry['target'][:16]}", fill=colour, font=font)

    for entry in plate_check.get("leaks", []):
        mark(entry, BLOCKED_COLOUR, "leak")
    for entry in plate_check.get("misses", []):
        mark(entry, (240, 180, 90), "miss")
    for entry in plate_check.get("missing", []):
        mark(entry, (200, 140, 230), "missing")
    guide = plate_check.get("guide")
    if guide and guide.get("shifted_xy"):
        gx, gy = guide["shifted_xy"]
        gx, gy = gx * scale, gy * scale
        colour = GUIDE_COLOUR if guide.get("above_limit") else BLOCKED_COLOUR
        draw.ellipse([gx - 6, gy - 6, gx + 6, gy + 6], outline=colour, width=2)
        draw.text((gx + 8, gy - 6), "guide", fill=colour, font=font)
    banner = Image.new("RGB", (image.width, 26), (18, 26, 32))
    banner_draw = ImageDraw.Draw(banner)
    state = "VERIFIED" if plate_check.get("ok") else "FAILED"
    banner_draw.text((8, 7), f"Plate {plate_check['plate']} dither check · {state} · "
                     f"limit {level:g} · {frame.metadata.name[:40]}",
                     fill=(170, 240, 190) if plate_check.get("ok") else (240, 150, 150), font=font)
    composed = Image.new("RGB", (image.width, image.height + 26), (12, 16, 20))
    composed.paste(banner, (0, 0))
    composed.paste(image, (0, 26))
    return png_bytes(np.asarray(composed))
