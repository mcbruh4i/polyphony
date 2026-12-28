"""Four-voice wavetable synthesiser. Pure NumPy, preallocated, safe to call from an audio callback."""
import numpy as np

VOICES = 4
TABLE = 2048
HARMONICS = (                                  # bass, tenor, alto, soprano
    (1, .75, .55, .38, .24, .15, .08),
    (1, .08, .42, .05, .18, .03, .06),
    (1, .45, .10, .22, .04, .06),
    (1, .22, .09, .03),
)
LEVELS = (0.30, 0.22, 0.20, 0.18)
SIDE, DETUNE = 0.25, 1.0028                    # a quiet detuned copy gives stereo warmth
ATTACK, CROSSFADE, LEVEL_TAU = 0.070, 0.060, 0.050
MAX_FRAMES = 4096


def wavetable(harmonics) -> np.ndarray:
    x = 2 * np.pi * np.arange(TABLE + 1) / TABLE
    y = sum(a * np.sin((k + 1) * x) for k, a in enumerate(harmonics))
    return (y / np.abs(y).max()).astype(np.float32)


def frequency(midi: int) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


class Synth:
    def __init__(self, sample_rate: float):
        self.sample_rate = sample_rate
        self._tables = [wavetable(h) for h in HARMONICS]
        self._count = np.arange(1, MAX_FRAMES + 1, dtype=np.float64)
        self._position = np.empty(MAX_FRAMES)
        self._index = np.empty(MAX_FRAMES, np.intp)
        for name in ("_fraction", "_upper", "_ramp", "_wave", "_weight", "_mid", "_side"):
            setattr(self, name, np.empty(MAX_FRAMES, np.float32))
        self.note = [0] * VOICES               # sounding note
        self._next = [0] * VOICES              # crossfade target
        self._wanted = [0] * VOICES
        self._fade = [1.0] * VOICES            # crossfade progress, 1 = idle
        self._phase = np.zeros((VOICES, 2, 2))  # voice, crossfade slot, mid/side
        self.envelope = np.zeros(VOICES)
        self._amplitude = np.zeros(VOICES)
        self._gate = np.zeros(VOICES, dtype=bool)
        self._level = self._target_level = 0.5
        self._release = 0.35

    def set(self, notes=None, layers=0, intensity=0.7, release=0.35) -> None:
        if notes is not None:
            for v in range(VOICES):
                self._wanted[v] = int(notes[v])
        for v in range(VOICES):
            self._gate[v] = v < layers and self._wanted[v] > 0
        self._target_level = 10 ** ((-18 + 18 * min(max(intensity, 0.0), 1.0)) / 20)
        self._release = max(release, 0.02)

    def _oscillate(self, voice, slot, channel, frames, note, out) -> None:
        step = frequency(note) * (DETUNE if channel else 1.0) * TABLE / self.sample_rate
        position = self._position[:frames]
        np.multiply(self._count[:frames], step, out=position)
        position += self._phase[voice, slot, channel]
        self._phase[voice, slot, channel] = position[-1] % TABLE
        np.fmod(position, TABLE, out=position)
        index = self._index[:frames]
        np.copyto(index, position, casting="unsafe")
        fraction = self._fraction[:frames]
        np.subtract(position, index, out=fraction, casting="unsafe")
        upper = self._upper[:frames]
        np.take(self._tables[voice], index, out=out, mode="clip")
        index += 1
        np.take(self._tables[voice], index, out=upper, mode="clip")
        upper -= out
        upper *= fraction
        out += upper

    def _line(self, start, end, frames, out) -> None:
        np.multiply(self._count[:frames], (end - start) / frames, out=out, casting="unsafe")
        out += start

    def _layer(self, voice, slot, note, frames, gain, mid, side) -> None:
        wave = self._wave[:frames]
        for channel, target, scale in ((0, mid, 1.0), (1, side, SIDE)):
            self._oscillate(voice, slot, channel, frames, note, wave)
            wave *= gain
            wave *= scale
            target += wave

    def render(self, out: np.ndarray) -> None:
        for start in range(0, len(out), MAX_FRAMES):
            self._render(out[start:start + MAX_FRAMES])

    def _render(self, out: np.ndarray) -> None:
        frames = len(out)
        mid, side = self._mid[:frames], self._side[:frames]
        mid.fill(0.0)
        side.fill(0.0)
        dt = frames / self.sample_rate
        self._level += (self._target_level - self._level) * (1 - np.exp(-dt / LEVEL_TAU))
        for v in range(VOICES):
            if self._gate[v]:
                self.envelope[v] = min(1.0, self.envelope[v] + dt / ATTACK)
            else:
                self.envelope[v] = max(0.0, self.envelope[v] - dt / self._release)
            start = self._amplitude[v]
            end = self.envelope[v] ** 2 * self._level * LEVELS[v]
            self._amplitude[v] = end
            if start == 0.0:
                # Silent voice: adopt the new note with no crossfade from the old one.
                self.note[v], self._fade[v] = self._wanted[v], 1.0
                self._phase[v] = 0.0
                if end == 0.0:
                    continue
            elif self._fade[v] >= 1.0 and self._wanted[v] != self.note[v]:
                self._next[v], self._fade[v] = self._wanted[v], 0.0
                self._phase[v, 1] = 0.0
            ramp, weight = self._ramp[:frames], self._weight[:frames]
            self._line(start, end, frames, ramp)
            if self._fade[v] < 1.0:
                x0 = self._fade[v]
                x1 = min(1.0, x0 + dt / CROSSFADE)
                for slot, note, g0, g1 in (
                        (0, self.note[v], np.cos(np.pi / 2 * x0), np.cos(np.pi / 2 * x1)),
                        (1, self._next[v], np.sin(np.pi / 2 * x0), np.sin(np.pi / 2 * x1))):
                    self._line(g0, g1, frames, weight)
                    weight *= ramp
                    self._layer(v, slot, note, frames, weight, mid, side)
                self._fade[v] = x1
                if x1 >= 1.0:
                    self.note[v] = self._next[v]
                    self._phase[v, 0] = self._phase[v, 1]
            else:
                self._layer(v, 0, self.note[v], frames, ramp, mid, side)
        left, right = out[:, 0], out[:, 1]
        np.add(mid, side, out=left)
        np.subtract(mid, side, out=right)
        np.tanh(out, out=out)                  # soft limiter: output can never exceed 1.0
