# USV module (not built yet)

Ultrasonic vocalizations, live: a microphone array's audio, DAS to find and classify the calls, and Vocalocator to
place each call on an animal. It will be a module like `modules/pose`: its own package (`luc3d_live_usv`), in its own
environment (DAS's torch), with an entry point in the `luc3d_live.modules` group (`luc3d_feeds/modules.py` says what
it provides).

What it will read and publish, through the contract package (`packages/feeds`):

- reads: an audio ring of its own (the microphones' samples, stamped on the host clock, `luc3d_feeds.clock`), and the
  pose module's results ring, to put calls on animals
- publishes: `<feed>-usv-results`, one row per call (its time, type, score and the animal it came from)
