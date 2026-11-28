# NightWitness

NightWitness is a local image workspace for two night exposures with a supplied detector offset. It retains the original measurements and support masks and shows the difference between a fixed detector point and the point corresponding to the same scene position.

Run `docker compose up --build -d` and open `http://127.0.0.1:8241/`. For an offline build, use the local Python 3.11 image and put the pinned wheels in `.wheelhouse/`. The Compose volume retains original captures, findings and saved point readings.

- Open the synthetic A-9 field or import your own two exposures with the same detector dimensions and orientation.
- Choose **Sky mark ledger**, mark an original detector point, choose its intended use and enter the known displacement. A positive column displacement means the same sky position is farther right in the later exposure. The ledger only saves a mark whose original pixel is measured and reaches the original bright-point limit.
- Intended use is either **Sky candidate** (keep the same sky position for a later repeat) or **Detector suspect** (flag a fixed detector position for later review).
- On the later exposure, choose **Dither comparison** and select **Saved sky mark**. The saved geometry also reselects the actual original exposure. Both native positions and measured support are shown.
- A **Sky candidate** is recorded when the same sky point is measured and reaches the original bright-point limit, even if the fixed detector point is also bright. A **Detector suspect** is recorded only when the fixed detector point is measured and reaches the limit while the same sky point is measured and below it. A missing same-sky reading or a bright same-sky reading is not enough; decisions use the unrounded measurements.
- After **Verify finding**, the saved repeat offers its purpose's follow-up: **Download sky cutout** for a sky candidate, or **Open detector point** for a detector suspect. Both act on the current exposure and the saved original position.
- **Download sky cutout** crops the measured current input around the supplied scene position. **Open detector point** reopens the current native detector location in the ordinary spot viewer.
- **Sky background ledger** and **Sky background repeat** separately record and reopen a fixed native background patch.

The repeat does not change the saved purpose, and the exercise does not register images, identify astronomical sources or correct detector defects. [Space Telescope Science Institute dither guide](https://hst-docs.stsci.edu/drizzpac/chapter-2-observational-dithering-options-for-drizzling-data/2-1-dithering-strategies)
