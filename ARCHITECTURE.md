# Polyphony: technical architecture

An offline instrument: two hands seen by a webcam play four synthesised voices.
"Measured" below means measured on the development VM (4-core Xeon, Linux, virtual sound card,
no webcam). None of it was measured on the target Windows laptop.

## 0. Challenged assumptions

| Assumption | Finding | Decision |
|---|---|---|
| Use the newest MediaPipe | Releases from 0.10.35 (Windows) and 1.0 (Linux) contain a usage-logging endpoint; 1.5.0 was traced connecting to `play.googleapis.com` during inference. No Python opt-out was found. | Pin **0.10.33** (endpoint absent; no connections in the trace). |
| Any recent MediaPipe runs on Windows | The unsigned `libmediapipe.dll` (≥0.10.30) is blocked by Windows 11 Smart App Control ([issue 6390](https://github.com/google-ai-edge/mediapipe/issues/6390)). | `setup.bat --sac` installs 0.10.21. Not tested on Windows. |
| Threads keep audio independent | A Python audio callback shares the GIL with painting and pre/post-processing. Under a heavy UI load at the default 5 ms switch interval it underflowed (about 5-10 % of callbacks, gaps near 1.9 s). At 1 ms it stopped underflowing but callback p99 (about 7 ms) exceeded the 5.3 ms block. | Audio runs in **its own process** (callback p99 < 0.5 ms, 0 underflows under the same load). |
| QPainter glow is cheap | Four wide anti-aliased strokes per path cost 23 ms (720p) to 33 ms (1080p) per frame. | Quarter-resolution glow layer (3-6 ms) plus one crisp stroke. |
| Array index identifies a hand | It does not. MediaPipe also labels hands as seen in an unmirrored image. | Invert the label on the mirrored frame; track by wrist continuity; `S` swaps. |
| "Latency" is one number | The 120 ms stability hold dominates gesture latency by design; frame-to-command and device buffering are separate. | Report them separately; never call command latency "heard latency". |
| Greedy voice leading is good enough | With the specified cost, `F G C` is equal for both methods. | Show equality honestly. The reproducible difference is `C Am F G` twice: live 34, exact 26. |
| Parallel fifths must be forbidden | The specification asks for an explicit penalty, not a ban. | Leap over 7 costs 8, a parallel fifth 6, a parallel octave 8. Every chord pair still has a finite move. |

Hidden risks that remain: webcam motion blur and backlight; handedness errors when hands cross
or are seen from the back; thumb ambiguity between four and five; Windows audio drivers; camera
open time and exclusive use by other apps.

The full specification, including the gesture map and the voicing rules, is now the source of
the ranges, chord names and cost weights in `config.py`, `music.py` and `validator.py`.

## 1. Modules and directory

```
polyphony/
  config.py      tunable constants
  music.py       voicing states, cost, live solver, exact solver      (NumPy only)
  validator.py   independent rule checker; imports nothing of ours
  recording.py   take capture, JSON, phrases, re-arrangement
  gestures.py    features, shape reader, debouncer, hand tracker
  controller.py  performance state machine; no Qt, camera or audio
  synth.py       four-voice wavetable DSP
  audio.py       audio process, shared-memory protocol, watchdog
  vision.py      capture thread, inference thread
  ui.py          Qt widget: input, timers, painting
  __main__.py    wiring
tests/  tools/  samples/  setup_app.py  run.bat  run.sh
```

Dependency direction: `ui → controller → {gestures, music, recording → validator}`;
`audio → synth`; `vision → config`. Nothing imports `ui`.

## 2. Interfaces and data contracts

```
VisionResult(seq, captured_at, frame: mirrored BGR, hands: [(label, score, float32[21,2] px)], inference_ms)
HandTracker.update(t, hands, width) -> {"left": pts, "right": pts}
ShapeReader.read(pts) -> "1"|"2"|"2t"|"3"|"4"|"5"|"fist"|"ambiguous"
Controller.on_hands(t, hands, w, h) / key_down / key_up / tick(t) / stop(t)
  reads: chord|None, notes (b,t,a,s)|None, audible_layers 0-4, intensity 0-1, release s
AudioEngine.send(notes, layers, intensity, release)      # also the heartbeat
music.solve_live(chords) / solve_exact(chords) -> [(b,t,a,s)]
validator.validate_phrase(chords, voicings) -> {"hard": [...], "soft": [...]}
```

Take file (`recordings/last.json`, version 1):

```json
{"version": 1, "duration": 19.67, "events": [
  {"t": 1.25, "input": "camera", "chord": "C", "notes": [48,55,64,72], "layers": 1, "intensity": 0.62}]}
```

`chord: null` is silence (`notes: null`, `layers: 0`). Musical changes are stored immediately,
intensity at most 10 Hz, at most 30 s. Loading validates version, ordering, ranges and every voicing.

Shared audio block (float64, seqlock, one writer): `seq, notes[4], layers, intensity, release,
heartbeat, quit` one way; `state, sample_rate, latency, underflows, peak, envelope[4], callbacks,
worst_ms, startup_underflows` back.

## 3. Threading model

| Where | Work | Hand-off |
|---|---|---|
| UI process, capture thread | read camera, mirror once | one-slot mailbox (latest wins) |
| UI process, inference thread | RGB convert, `detect_for_video`, monotonic ms | `latest` reference |
| UI process, Qt thread | controller at 8 ms, paint at 33 ms | shared memory |
| Audio process, PortAudio callback | read block, render, write meters | none |

No queue exists, so no backlog can grow. The callback takes no lock, does no I/O and no logging;
all signal buffers are preallocated (NumPy still creates small temporary scalars and views).
`sys.setswitchinterval(0.001)` shortens GIL hand-offs between vision and painting.

## 4. State machines

Left hand (chord):

```
SILENT --shape S held 120 ms--> PLAYING(S)
PLAYING(S) --shape T held 120 ms--> PLAYING(T)
PLAYING --fist of either hand held 80 ms--> SILENT (40 ms release)
PLAYING --ambiguous or left hand absent or no frames for 300 ms--> SILENT
any --Stop/Space--> SILENT, and the held shape is ignored until it changes
```

Keyboard: last pressed key wins; releasing the last key waits 120 ms (so legato works) and fades.
No hand timeout applies.

Modes: `LIVE ⇄ REPLAY`. Replay ignores hands and keys for the performance; Stop always exits.
Right hand: height selects 1-4 layers with hysteresis; absent right hand keeps the last value.

## 5. Mathematics

**Smoothing.** `p ← p + (1 − e^(−Δt/τ)) (x − p)`, τ = 40 ms, reset after 400 ms absence.

**Finger openness.** Pixel coordinates (so the 4:3 aspect does not distort angles):
`o = ½·sat((θ_PIP − 100)/65) + ½·sat((ρ − 1.0)/0.25)`, `ρ = |tip−wrist| / |pip−wrist|`.
Open if `o ≥ 0.70`, closed if `o ≤ 0.45`, otherwise ambiguous.

**Thumb.** `u = (p4 − p5)·ê / s`, `ê` = unit(p5 − p17), `s = max(|p9−p0|, 1.05|p5−p17|)`.
Five if `u ≥ 0.15`, four if `u ≤ 0`, otherwise keep the previous answer.

**Tilt.** Angle from vertical of the wrist to the middle-finger base (`p9 − p0`); enter Am at 25°, leave below 15°. The sign does not matter.
**Raised hand.** `|tilt| ≤ 80°`, else ambiguous. A deliberate Am lean stays inside that limit.

**Voicing state.** `(b,t,a,s)` with ranges 40-60, 48-67, 55-74, 60-81; strictly ascending; spacing
≤ 19, 12, 12; all three chord tones present. 60-70 states per chord.

**Transition cost** from `v` to `w`, `δ = |w − v|`:

```
c = Σ δᵢ + 8·(number of voices with δᵢ > 7) + 6·parallel fifths + 8·parallel octaves
```

Parallel motion is a penalty, not a ban. Ties take the candidate closest to the range centres.

**Exact solution.** Shortest path over the lattice (Viterbi). Matrices are cached per chord pair.
Both solvers share states, cost and opening voicing (closest to the range centres), and restart
after every silence.

**Synthesis.** Linear-interpolated wavetables (2048), continuous phase, mid plus a detuned side
copy. Gain per voice `e²·level·L_v`, `e` linear attack 70 ms, release 150 or 350 ms, ramped per
block. Note change: equal-power crossfade (cos/sin) over 60 ms on that voice only. Master `tanh`.

## 6. Critical pseudocode

```
on_hands(t, detections):
    roles = assign(detections)          # minimise Σ (wrist distance/width + 0.25·score if label disagrees)
    if right: layers = step_with_hysteresis(layers, palm_y)
    if both:  intensity = ema(intensity, sat((palm_distance − 0.20)/0.48), τ = 80 ms)
    if left is absent: restart candidate; return
    shape = read(left)
    if shape == ambiguous: restart candidate; return
    if blocked == shape: return else blocked = None
    if stable(shape, 80 ms if fist else 120 ms): chord = map(shape); notes = next_live(prev, chord)

solve_exact(chords):
    D = [∞]*S₀; D[start] = 0
    for (a,b) in pairs(chords):
        total = D[:,None] + T[a,b]; back.push(argmin(total, 0)); D = min(total, 0)
    follow back pointers from argmin(D)

callback(out):
    s1 = block.seq; copy = block; if s1 even and block.seq == s1: apply(copy)
    if heartbeat unchanged for 0.5 s of audio: layers = 0
    render(out); publish envelopes, peak, counters

capture: forever: frame = mirror(read()); slot = (seq, now, frame); event.set()
infer:   forever: wait; if slot.seq is new: ms = max(last+1, now_ms); latest = detect(slot)
```

## 7. Performance budgets

| Item | Budget | Measured on the VM |
|---|---|---|
| Inference per frame (app running) | < 25 ms | p50 13-14 ms, p95 16-20 ms |
| Frame read → audio command (excludes the hold) | < 40 ms | p50 about 19-20 ms |
| Stability hold | 120 ms (fist 80) | by design, plus up to one frame |
| Audio callback | < 50 % of block | worst 3 ms; synth p99 about 0.25 ms |
| Device output latency | platform dependent | PortAudio reported 40 ms (virtual card) |
| Underflows after the first second | 0 | 0 in the recorded runs |

Press `D` to see these numbers live on the real laptop.

## 8. Dependencies

Python 3.11 x64. Exact pins in `requirements.txt`; resolution was checked for Windows, Linux and
macOS, installation only on Linux. Exactly one OpenCV package (`opencv-contrib-python`, which
MediaPipe requires). Qt 6.9 supports Windows 10 1809 and later. The model is downloaded once,
verified by SHA-256 and loaded from a byte buffer (MediaPipe cannot open non-ASCII paths on Windows).

## 9. Failure recovery

| Failure | Behaviour |
|---|---|
| No camera / camera stops / model missing / tracker error | message, automatic keyboard mode |
| Frames stall | release after 300 ms |
| No audio device or it stops | message; visuals, recording and optimisation continue (restart to retry) |
| UI freezes or crashes | audio watchdog releases after 0.5 s; audio process exits with its parent |
| Corrupt or missing take | rejected with a message |
| Window loses focus | held keys are released |

## 10. Testing strategy

`pytest` covers: C→Am→F→G from landmarks, real MediaPipe sample landmarks, tilt jitter, single
change on a 2 s hold, fist / absence / stall / Stop, role tracking; every state has a legal move for
every chord pair, validator negative cases, generator and validator agreement on random pairs,
exact ≤ live on 200 random phrases, brute-force optimality, the `C Am F G` twice difference; numerical silence
after release, click detector with a negative control, held voices; take round-trip and rejection.

Manual, on the target laptop: camera gestures in real light, both hands crossing, `tools/check_audio.py`,
unplugging headphones, Persian folder names, Smart App Control.

Gesture thresholds were tuned on one half of 1690 single-hand HaGRID stills
([subset on Hugging Face](https://huggingface.co/datasets/ntsrigaud/hagrid-subset)) and checked on
the other half (n = 324): 95.4 % correct, 0.6 % wrong chord, 4.0 % ambiguous (holds the previous
chord). These are still photos of other people, not webcam video. No images are shipped.

## 11. Implementation order and checklist

- [x] 1. Pin and install dependencies; verified model download
- [x] 2. Camera → landmarks → one chord → safe silence
- [x] 3. Gesture features, debouncer, tracker, controller tests
- [x] 4. Voicing states, live and exact solvers, validator
- [x] 5. Synth, audio process, watchdog
- [x] 6. Recording, replay, optimise, A/B
- [x] 7. Stage UI, keyboard mode
- [x] 8. Offline run, scripted end-to-end run, documentation
- [ ] 9. On the laptop: real webcam, real speakers, Windows setup (`run.bat`)
- [ ] 10. If gestures misfire, adjust `config.py`; re-run `pytest`
