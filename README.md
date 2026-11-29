# NightWitness

NightWitness is a local image workspace for two night exposures with a supplied detector offset. It retains the original measurements and support masks and shows the difference between a fixed detector point and the point corresponding to the same scene position.

Run `docker compose up --build -d` and open `http://127.0.0.1:8241/`. For an offline build, use the local Python 3.11 image and put the pinned wheels in `.wheelhouse/`. The Compose volume retains original captures, findings and saved point readings.

- Open the synthetic A-9 field or import your own two exposures with the same detector dimensions and orientation.
- Choose **Sky mark ledger**, mark an original detector point and enter the known displacement. A positive column displacement means the same sky position is farther right in the later exposure.
- On the later exposure, choose **Dither comparison** and select **Saved sky mark**. The saved geometry also reselects the actual original exposure. Both native positions and measured support are shown.
- **Download sky cutout** crops the measured current input around the supplied scene position. **Open detector point** reopens the current native detector location in the ordinary spot viewer.
- **Sky background ledger** and **Sky background repeat** separately record and reopen a fixed native background patch.
- **Slit plate opening plan** builds a multi-object slit-plate schedule on native pixels. Each target window is checked with the *Native bright islands* bright limit (fully measured, exactly one island); the intensity-weighted centroid is rounded to the nearest native pixel and the lamp-calibrated, same-size inclusive spectrum rectangle is placed from whole-pixel offsets. Spectra touching a shared pixel, or falling off the detector, cannot share a plate. Same-time comparison pairs are kept on one plate where possible and otherwise listed as time-split. Each plate gets an isolated guide star, a direct-imaging plate view, and per-frame dither checks (foreign light leaks, target misses and missing measurements are reported separately). A plan is only releasable when it fits the scheduled plate count and every plate verifies on every frame.

The exercise uses a procedural field. The viewer does not register images, identify astronomical sources or correct detector defects. Small known pointing offsets are used to move a sky position across detector sites. [Space Telescope Science Institute dither guide](https://hst-docs.stsci.edu/drizzpac/chapter-2-observational-dithering-options-for-drizzling-data/2-1-dithering-strategies)
