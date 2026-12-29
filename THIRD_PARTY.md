# Third-party sources and licences

Nothing below is copied into this repository except the landmark coordinates noted at the end.

| Component | Version | Licence | Source |
|---|---|---|---|
| MediaPipe | 0.10.33 (fallback 0.10.21) | Apache-2.0 | https://github.com/google-ai-edge/mediapipe |
| Hand Landmarker model, float16 v1 | SHA-256 `fbc2a300…07cde1` | Apache-2.0 per Google's model card | https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker |
| OpenCV (contrib wheel; bundles FFmpeg, LGPL) | 4.14.0.94 (fallback 4.11.0.86) | Apache-2.0 | https://github.com/opencv/opencv-python |
| NumPy | 2.4.6 (fallback 1.26.4) | BSD-3-Clause and others | https://numpy.org |
| sounddevice (bundles PortAudio, MIT) | 0.5.6 | MIT | https://python-sounddevice.readthedocs.io |
| PySide6 Essentials / Qt | 6.9.3 | LGPL-3.0-only or GPL | https://pyside.org |
| pytest | 9.2.0 | MIT | https://docs.pytest.org |
| Instrument Serif | bundled `assets/fonts/InstrumentSerif-Regular.ttf` | SIL Open Font License 1.1, see `assets/fonts/OFL-instrumentserif.txt` | https://github.com/Instrument/instrument-serif |
| IBM Plex Mono | bundled `assets/fonts/IBMPlexMono-Regular.ttf` | SIL Open Font License 1.1, see `assets/fonts/OFL-ibmplexmono.txt` | https://github.com/IBM/plex |

Pulled in by MediaPipe: absl-py (Apache-2.0), flatbuffers (Apache-2.0), matplotlib (matplotlib
licence), cffi (MIT-0); the 0.10.21 fallback also pulls jax, protobuf, scipy and sentencepiece.

`tests/real_hands.json` holds 21-point coordinates computed from MediaPipe's public sample images
(`pointing_up`, `victory`, `fist`; Apache-2.0).

Gesture thresholds were tuned against a [HaGRID subset](https://huggingface.co/datasets/ntsrigaud/hagrid-subset)
(listed as MIT on its card; the original [HaGRID](https://github.com/hukenovs/hagrid) has its own
licence). No images or landmarks from it are included.

If you redistribute a packaged binary, check the LGPL obligations of Qt.
