# NightWitness

NightWitness is a local image workspace for two night exposures with a supplied detector offset. It retains the original measurements and support masks and shows the difference between a fixed detector point and the point corresponding to the same scene position.

Run `docker compose up --build -d` and open `http://127.0.0.1:8241/`. For an offline build, use the local Python 3.11 image and put the pinned wheels in `.wheelhouse/`. The Compose volume retains original captures, findings and saved point readings.

- Open the synthetic A-9 field or import your own two exposures with the same detector dimensions and orientation.
- Choose **Sky mark ledger**, mark an original detector point and enter the known displacement. A positive column displacement means the same sky position is farther right in the later exposure.
- On the later exposure, choose **Dither comparison** and select **Saved sky mark**. The saved geometry also reselects the actual original exposure. Both native positions and measured support are shown.
- **Download sky cutout** crops the measured current input around the supplied scene position. **Open detector point** reopens the current native detector location in the ordinary spot viewer.
- **Sky background ledger** and **Sky background repeat** separately record and reopen a fixed native background patch.

The exercise uses a procedural field. The viewer does not register images, identify astronomical sources or correct detector defects. Small known pointing offsets are used to move a sky position across detector sites. [Space Telescope Science Institute dither guide](https://hst-docs.stsci.edu/drizzpac/chapter-2-observational-dithering-options-for-drizzling-data/2-1-dithering-strategies)

## Eclipsing-star make-up scheduling and verification

The `nightwitness.eclipse` package only schedules make-up exposures and verifies returned frames; it never changes the photometry rules. A confirmed out-of-eclipse template carries three square apertures — target, in-field comparison star and empty sky — that travel together on every exposure by that exposure's known whole-pixel column/row offset.

Photometry follows the Sky mark ledger convention: each aperture's brightness is the mean **linear** luminance over the pixels actually covered inside the square. Every frame subtracts its own sky reading from the target and comparison apertures, then divides target by comparison. A cell is **low** when the ratio is at or below the template ratio times the supplied proportion, otherwise **high**. A cell stays **unknown** when any aperture contains an unmeasured sample or when the sky-subtracted comparison value is not positive; unknown cells impose no constraint.

- Candidate periods are whole calendar cells. For each period, every possible unknown start cell whose fixed-length consecutive low block still fits all of history (across the whole night and the historical plates) survives as a hypothesis.
- `POST /api/workspaces/<id>/eclipse/schedule` reads the template and history by calendar cell and returns a fixed-size make-up card. A period is guaranteed to be recognised only when every still-compatible start — and no competing period — shares a distinct signature over the chosen cells. The card maximises guaranteed periods, then minimises opening runs (bookings at most `max_run_gap` cells apart count as one run), then secures the focus period, breaking remaining ties toward smaller cell numbers. It reports which periods are guaranteed, which remain unsecured and whether the focus period needs an extra trip. If history rules out every period/start it reports a history conflict instead.
- Saving the finding (`"save": true`, or the CLI `--save`) writes the exact cells to shoot and the guarantees under the workspace's `eclipse/` directory.
- `POST /api/workspaces/<id>/eclipse/verify` re-reduces the returned frames with the same three apertures and each frame's own offset and sky. Missed planned cells stay unknown. From the surviving interpretations and the next shift's bookable cells it returns `verify` with a guaranteed low-state reservation when **all** interpretations are low in one cell, `no_window` when some interpretation has no low cell available, `pending` when each has a low but none is shared, and `return_conflict` when no period/start fits history plus the returned frames.

The same logic is available offline:

```
python -m nightwitness.eclipse schedule campaign.json --save --data-dir data
python -m nightwitness.eclipse verify   verification.json --finding data/eclipse-finding-*.json
```

Frames may be supplied either as stored detector captures (`frame_id`, using their support masks) or as explicit numeric square `patches` keyed by aperture role, which keeps the scheduling logic fully testable without images.

