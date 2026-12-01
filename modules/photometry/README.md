# Photometry module (not built yet)

Fiber photometry, live: each fiber's signal and its isosbestic control, corrected and stamped on the host clock, so
that the view and closed-loop rules can use it beside the poses. It will be a module like `modules/pose`: its own
package (`luc3d_live_photometry`), in its own environment, with an entry point in the `luc3d_live.modules` group
(`luc3d_feeds/modules.py` says what it provides).

- reads: the photometry system's samples (its own ring, or its API)
- publishes: `<feed>-photometry-results`, one row per sample block (each fiber's corrected signal)
