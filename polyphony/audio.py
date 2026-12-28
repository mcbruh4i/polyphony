"""Audio in its own process, so camera work and painting can never hold its GIL.

The UI publishes a fixed-size control block in shared memory (seqlock, single writer).
Nothing is queued, so nothing can fall behind.
"""
import multiprocessing as mp
import sys
import time

import numpy as np

SEQ, NOTES, LAYERS, INTENSITY, RELEASE, BEAT, QUIT = 0, slice(1, 5), 5, 6, 7, 8, 9
STATE, RATE, LATENCY, UNDERFLOWS, PEAK, ENVELOPE, CALLBACKS, WORST_MS = 10, 11, 12, 13, 14, slice(15, 19), 19, 20
STARTUP_UNDERFLOWS = 21
SIZE = 24
STARTING, RUNNING, FAILED = 0.0, 1.0, -1.0
HEARTBEAT_TIMEOUT = 0.5
SETTLE = 1.0


class Callback:
    """The whole real-time path: read the block, render, report. No locks, files or logging."""

    def __init__(self, synth, block: np.ndarray):
        self.synth, self.block = synth, block
        self.copy = np.zeros(10)
        self.beat, self.silent_for = -1.0, 0.0
        self.elapsed = 0.0

    def __call__(self, outdata, frames, timing, status):
        started = time.perf_counter()
        block, copy = self.block, self.copy
        first = block[SEQ]
        np.copyto(copy, block[:10])
        if first % 2 == 0 and block[SEQ] == first:     # a torn read keeps the previous settings
            beat = block[BEAT]
            if beat != self.beat:
                self.beat, self.silent_for = beat, 0.0
            else:
                self.silent_for += frames / self.synth.sample_rate
            layers = int(copy[LAYERS]) if self.silent_for < HEARTBEAT_TIMEOUT else 0
            self.synth.set(copy[NOTES] if copy[1] > 0 else None, layers, copy[INTENSITY], copy[RELEASE])
        self.synth.render(outdata)
        self.elapsed += frames / self.synth.sample_rate
        if status.output_underflow:             # opening a stream often underflows once; count apart
            block[UNDERFLOWS if self.elapsed > SETTLE else STARTUP_UNDERFLOWS] += 1
        block[ENVELOPE] = self.synth.envelope
        block[PEAK] = max(outdata.max(), -outdata.min())
        block[CALLBACKS] += 1
        block[WORST_MS] = max(block[WORST_MS], (time.perf_counter() - started) * 1000)


def _open_stream(sd, block):
    """Prefer WASAPI on Windows (MME adds a lot of buffering), then fall back to safer settings."""
    attempts = []
    if sys.platform == "win32":
        for api in sd.query_hostapis():
            if "WASAPI" in api["name"] and api["default_output_device"] >= 0:
                attempts.append({"device": api["default_output_device"], "latency": "low",
                                 "extra_settings": sd.WasapiSettings(auto_convert=True)})
    attempts += [{"latency": 0.04}, {"latency": "high"}]
    from .synth import Synth
    error = None
    for options in attempts:
        try:
            device = sd.query_devices(options.get("device"), "output")
            rate = float(device["default_samplerate"])
            callback = Callback(Synth(rate), block)
            warm = np.zeros((512, 2), np.float32)
            callback.synth.render(warm)
            stream = sd.OutputStream(samplerate=rate, channels=2, dtype="float32", blocksize=0,
                                     callback=callback, **options)
            stream.start()
            return stream, rate
        except Exception as caught:                    # PortAudio raises several types
            error = caught
    raise RuntimeError(error)


def _child(shared, message):
    block = np.frombuffer(shared, dtype=np.float64)
    try:
        import sounddevice as sd
        stream, rate = _open_stream(sd, block)
    except Exception as error:
        message.value = str(error).encode("utf-8", "replace")[:250]
        block[STATE] = FAILED
        return
    block[RATE], block[LATENCY], block[STATE] = rate, stream.latency, RUNNING
    parent = mp.parent_process()
    try:
        while block[QUIT] == 0 and parent.is_alive() and stream.active:
            time.sleep(0.05)
        if not stream.active:
            message.value = b"Audio device stopped"
            block[STATE] = FAILED
        time.sleep(0.25 if block[QUIT] else 0.0)
    finally:
        stream.abort()
        stream.close()


class AudioEngine:
    def __init__(self):
        context = mp.get_context("spawn")
        self._shared = context.RawArray("d", SIZE)
        self._message = context.Array("c", 256, lock=False)
        self.block = np.frombuffer(self._shared, dtype=np.float64)
        self._process = context.Process(target=_child, args=(self._shared, self._message), daemon=True)
        self._process.start()

    def send(self, notes, layers: int, intensity: float, release: float) -> None:
        block = self.block
        block[SEQ] += 1                                # odd: write in progress
        if notes:
            block[NOTES] = notes
        block[LAYERS], block[INTENSITY], block[RELEASE] = layers, intensity, release
        block[BEAT] += 1
        block[SEQ] += 1

    @property
    def error(self) -> str:
        if self.block[STATE] == FAILED:
            return self._message.value.decode("utf-8", "replace") or "Audio unavailable"
        if not self._process.is_alive():
            return "Audio process exited"
        return ""

    @property
    def running(self) -> bool:
        return self.block[STATE] == RUNNING and self._process.is_alive()

    def envelopes(self):
        return self.block[ENVELOPE].copy()

    def stats(self) -> dict:
        b = self.block
        return {"sample_rate": int(b[RATE]), "output_latency_ms": round(float(b[LATENCY]) * 1000, 1),
                "underflows": int(b[UNDERFLOWS]), "startup_underflows": int(b[STARTUP_UNDERFLOWS]), "callbacks": int(b[CALLBACKS]),
                "worst_callback_ms": round(float(b[WORST_MS]), 2)}

    def close(self) -> None:
        if self._process.is_alive():
            self.send(None, 0, 0.0, 0.1)
            self.block[QUIT] = 1
            self._process.join(timeout=2.0)
            if self._process.is_alive():
                self._process.terminate()
