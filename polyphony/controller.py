"""The performance state machine. No Qt, camera or audio here, so it is fully testable."""
import math

from . import config, gestures, music, recording

LIVE, REPLAY = "live", "replay"
STOP_RELEASE, LAYER_RELEASE = 0.04, 0.35


class Controller:
    def __init__(self, input_mode: str = "camera"):
        self.input_mode = input_mode
        self.mode = LIVE
        self.chord = None
        self.notes = None
        self.layers = 1
        self.intensity = config.DEFAULT_INTENSITY
        self.release = STOP_RELEASE
        self.tracker = gestures.HandTracker()
        self.shapes = gestures.ShapeReader()
        self.debounce = gestures.Debouncer()
        self.right_fist = gestures.Debouncer()
        self.recorder = recording.Recorder()
        self.take = None
        self.arrangements = None
        self.comparing = False            # show the comparison until someone plays again
        self.version = "live"
        self.hands = {}
        self.shape = None                 # latest raw reading of the left hand
        self.message = ""
        self.changed_at = None            # time of the last audible chord change
        self.idle = True                  # nobody in view; the stage shows its guide again
        self._quiet_until = 0.0           # after Stop, poses only set the baseline until this time
        self._need_fresh = False          # after silence, the pose already showing must not restart sound
        self._held_at_silence = None
        self._fist_latched = False        # a fist is still closed; wait until it opens
        self._right_seen = False          # right hand has taken over layers and intensity
        self._right_closed = False
        self._unclear_since = None
        self._left_seen = 0.0
        self._hands_seen = 0.0
        self._last_frame = None
        self._last_intensity_at = None
        self._keys = []
        self._key_released_at = None
        self._replay_start = 0.0
        self._replay_take = None

    # ----- output ---------------------------------------------------------
    @property
    def audible_layers(self) -> int:
        return self.layers if self.chord else 0

    @property
    def status(self) -> str:
        if self.input_mode == "keyboard":
            return "PLAYING" if self.chord else "READY"
        if self._fist_latched or self.shape == gestures.FIST or self._right_closed:
            return "FIST"
        if self._need_fresh and self.chord is None:
            return "SHOW A NEW GESTURE"
        if "left" not in self.hands:
            return "NO LEFT HAND"
        if self.shape == gestures.AMBIGUOUS:
            return "UNCLEAR"
        return "PLAYING" if self.chord else "READY"

    def state(self) -> dict:
        return {"input": self.input_mode, "chord": self.chord, "notes": self.notes,
                "layers": self.layers, "intensity": self.intensity}

    def _set_chord(self, now, chord) -> None:
        if chord is None:
            if self.chord is not None:
                self.release = STOP_RELEASE
            self.chord = self.notes = None
        elif chord != self.chord:
            previous = (self.chord, self.notes) if self.chord else None
            self.notes = music.next_live(previous, chord)
            self.comparing = False
            self.chord = chord
            self.changed_at = now
            self._need_fresh = False

    def _set_layers(self, layers) -> None:
        if layers < self.layers:
            self.release = LAYER_RELEASE
        self.layers = layers

    def _record(self, now) -> None:
        if self.recorder.active and not self.recorder.update(now, self.state()):
            self.finish_recording(now)

    def _silence(self, now, fresh=True) -> None:
        self._set_chord(now, None)
        self.release = STOP_RELEASE
        if fresh:
            self._need_fresh = True
            self._held_at_silence = self.shape if self.shape not in (None, gestures.AMBIGUOUS, gestures.FIST) else None
            self.debounce.reset(self._held_at_silence)

    # ----- camera ---------------------------------------------------------
    def on_hands(self, now: float, hands, width: int, height: int) -> None:
        self._last_frame = now
        self.hands = self.tracker.update(now, hands, width)
        if self.hands:
            self._hands_seen, self.idle = now, False
        if self.input_mode != "camera" or self.mode != LIVE:
            return
        left, right = self.hands.get("left"), self.hands.get("right")
        if right is not None:
            self._right_seen = True
            y = float(gestures.palm_center(right)[1]) / height
            self._set_layers(gestures.layers_for_height(y, self.layers))
            self._right_closed = gestures.right_fist(right)
            if self.right_fist.update(now, "fist" if self._right_closed else "open", config.FIST_HOLD):
                if self._right_closed:
                    self._fist_latched = True
                    self._silence(now)
        else:
            self._right_closed = False
            self.right_fist.reset()
            if left is not None and not self._right_seen:
                self._set_layers(4)
                self.intensity = config.LEFT_ONLY_INTENSITY
        if left is not None and right is not None:
            target = gestures.intensity_for_hands(left, right, width)
            dt = 0.033 if self._last_intensity_at is None else now - self._last_intensity_at
            self._last_intensity_at = now
            alpha = 1.0 - math.exp(-max(dt, 0.0) / 0.08)
            self.intensity += alpha * (target - self.intensity)
        if left is not None:
            self._left_seen = now
            self._on_shape(now, self.shapes.read(left))
        else:
            self.shape = None
            self.debounce.interrupt()
            self._held_at_silence = None          # a hand that left and came back is a new gesture
            self._unclear_since = now if self._unclear_since is None else self._unclear_since
        self._record(now)

    def _on_shape(self, now, shape) -> None:
        self.shape = shape
        if shape == gestures.AMBIGUOUS:
            self.debounce.interrupt()
            self._unclear_since = now if self._unclear_since is None else self._unclear_since
            return
        self._unclear_since = None
        if shape == gestures.FIST:
            self._fist_latched = True
        elif self._fist_latched and not self._right_closed:
            self._fist_latched = False
            self.debounce.reset()
        if now < self._quiet_until:
            self.debounce.reset(shape)
            return
        if self._need_fresh and self._held_at_silence and shape != self._held_at_silence:
            self._held_at_silence = None
        if self._need_fresh and shape == self._held_at_silence:
            self.debounce.reset(shape)
            return
        if self._fist_latched and shape != gestures.FIST:
            return
        hold = config.FIST_HOLD if shape == gestures.FIST else config.CHORD_HOLD
        if self.debounce.update(now, shape, hold):
            if shape == gestures.FIST:
                self._silence(now)
            elif not self._fist_latched:
                self._set_chord(now, gestures.SHAPE_CHORD.get(shape))

    # ----- keyboard -------------------------------------------------------
    def key_down(self, now: float, chord: str) -> None:
        if self.input_mode != "keyboard" or self.mode != LIVE:
            return
        if chord in self._keys:
            self._keys.remove(chord)
        self._keys.append(chord)
        self._key_released_at = None
        self._set_chord(now, chord)
        self._record(now)

    def key_up(self, now: float, chord: str) -> None:
        if chord not in self._keys:
            return
        self._keys.remove(chord)
        if self._keys:
            self._set_chord(now, self._keys[-1])
            self._record(now)
        else:
            self._key_released_at = now

    def release_keys(self, now: float) -> None:
        for chord in list(self._keys):
            self.key_up(now, chord)

    def step_layers(self, now: float, delta: int) -> None:
        if self.mode == LIVE:
            self._set_layers(max(1, min(4, self.layers + delta)))
            self._record(now)

    def step_intensity(self, now: float, delta: float) -> None:
        if self.mode == LIVE:
            self.intensity = max(0.0, min(1.0, self.intensity + delta))
            self._record(now)

    def set_input_mode(self, now: float, mode: str) -> None:
        if mode == self.input_mode:
            return
        self.stop(now)
        self.input_mode = mode
        self.tracker.reset()
        self.hands, self._last_frame = {}, None
        self.debounce.reset()
        self.right_fist.reset()
        self._quiet_until = 0.0
        self._need_fresh = False
        self._fist_latched = False
        self._right_seen = False
        self.layers, self.intensity = 1, config.DEFAULT_INTENSITY

    def swap_hands(self, now: float) -> None:
        self.stop(now)
        self.tracker.swap = not self.tracker.swap
        self.tracker.reset()
        self.message = "Hands swapped" if self.tracker.swap else "Hands back to normal"

    # ----- time -----------------------------------------------------------
    def tick(self, now: float) -> None:
        if self.mode == REPLAY:
            self._tick_replay(now)
            return
        if self.input_mode == "keyboard":
            if self._key_released_at is not None and now - self._key_released_at >= config.KEY_RELEASE_GRACE:
                self._key_released_at = None
                self._set_chord(now, None)
        else:
            stalled = self._last_frame is not None and now - self._last_frame > config.FRAME_STALL
            missing = self._unclear_since is not None and now - self._unclear_since > config.HAND_GRACE
            gone = "left" not in self.hands and now - self._left_seen > config.HAND_GRACE
            if stalled:
                self.hands = {}
            if stalled or missing or gone:
                if self.chord is not None or not self._need_fresh:
                    self._silence(now)
                self.debounce.reset()
                self.shapes.reset()
                self._unclear_since = None
            if now - self._hands_seen > config.IDLE_RESET and not self.idle and not self.recorder.active:
                self.idle = True
                self._right_seen = False
                self.layers, self.intensity = 1, config.DEFAULT_INTENSITY
        self._record(now)

    # ----- transport ------------------------------------------------------
    def stop(self, now: float) -> None:
        """Highest priority: silence, end replay and recording, do not retrigger a held pose."""
        self.message = ""
        if self.recorder.active:
            self.recorder.update(now, {**self.state(), "chord": None})
            self.finish_recording(now)
        self.mode = LIVE
        self._keys, self._key_released_at = [], None
        self._ignore_held_pose(now)
        self._set_chord(now, None)
        self.release = STOP_RELEASE

    def _ignore_held_pose(self, now: float) -> None:
        """The pose already in the air stays silent until a different one, a fist or no hand is seen."""
        held = self.debounce.value or (self.shape if self.shape != gestures.AMBIGUOUS else None)
        self.debounce.reset(held)
        self._held_at_silence = held if held not in (None, gestures.FIST) else None
        self._need_fresh = True
        self._quiet_until = now + config.STOP_GUARD

    def toggle_record(self, now: float) -> None:
        if self.recorder.active:
            self.finish_recording(now)
            return
        if self.mode == REPLAY:
            self.stop(now)
        self.recorder.start(now, self.state())
        self.message = "Recording (30 s max)"

    def finish_recording(self, now: float) -> None:
        take = self.recorder.stop(now)
        if take is None:
            return
        if not any(event["chord"] for event in take["events"]):
            self.message = "Nothing was played. The previous take is kept."
            return
        self.take, self.arrangements, self.version = take, None, "live"
        try:
            recording.save(take)
            self.message = f"Saved {take['duration']:.1f} s take"
        except OSError as error:
            self.message = f"Take kept in memory, not saved: {error}"

    def _ensure_take(self) -> bool:
        if self.take is None:
            try:
                self.take = recording.load()
            except FileNotFoundError:
                self.message = "Nothing recorded yet. Press Record."
                return False
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.message = f"Cannot read recording: {error}"
                return False
        return True

    def optimize(self, now: float) -> None:
        if self.recorder.active:
            self.finish_recording(now)
        if not self._ensure_take():
            return
        self.arrangements, self.comparing, self.message = recording.compare(self.take), True, ""

    def replay(self, now: float, version: str = None) -> None:
        if self.recorder.active:
            self.finish_recording(now)
        if not self._ensure_take():
            return
        self.stop(now)
        self.version = version or self.version
        if self.version == "exact" and self.arrangements is None:
            self.optimize(now)
        self._replay_take = self.arrangements["exact"]["take"] if self.version == "exact" else self.take
        self.mode, self._replay_start = REPLAY, now
        self.comparing = self.arrangements is not None
        self.message = "Replaying " + ("B · exact offline" if self.version == "exact" else "A · as played")
        self._tick_replay(now)

    def toggle_version(self, now: float) -> None:
        self.replay(now, "exact" if self.version == "live" else "live")

    def _tick_replay(self, now: float) -> None:
        t = now - self._replay_start
        if t >= self._replay_take["duration"]:
            self.mode = LIVE
            self._set_chord(now, None)
            self.message = "Replay finished"
            self._ignore_held_pose(now)
            return
        event = recording.event_at(self._replay_take, t)
        if event is None:
            return
        notes = tuple(event["notes"]) if event["notes"] else None
        if event["chord"] != self.chord or notes != self.notes:
            if event["chord"] is None:
                self.release = STOP_RELEASE
            else:
                self.changed_at = now
            self.chord, self.notes = event["chord"], notes
        if event["chord"]:
            self._set_layers(max(1, event["layers"]))
        self.intensity = event["intensity"]
