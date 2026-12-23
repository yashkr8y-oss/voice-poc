import asyncio
import math
import struct
import threading
import time
import numpy as np


def _pcm_rms(pcm_bytes: bytes) -> float:
    sample_count = len(pcm_bytes) // 2
    if sample_count == 0:
        return 0.0
    samples = struct.unpack(f"<{sample_count}h", pcm_bytes[: sample_count * 2])
    mean_sq = sum(s * s for s in samples) / sample_count
    return math.sqrt(mean_sq)


async def _collect_stream_chunks(
    source,
    *,
    max_seconds: float,
    target_bytes: int | None = None,
) -> list[bytes]:
    reader = getattr(source, "read_chunks", None)
    if not callable(reader):
        raise AttributeError(f"{type(source).__name__} has no read_chunks method")

    stream = reader()
    if asyncio.iscoroutine(stream):
        stream = await stream

    chunks: list[bytes] = []
    total = 0
    start = time.monotonic()

    if hasattr(stream, "__aiter__"):
        async for item in stream:
            if item:
                pcm = bytes(item)
                chunks.append(pcm)
                total += len(pcm)
            if target_bytes is not None and total >= target_bytes:
                break
            if (time.monotonic() - start) >= max_seconds:
                break
    else:
        for item in stream:
            if item:
                pcm = bytes(item)
                chunks.append(pcm)
                total += len(pcm)
            if target_bytes is not None and total >= target_bytes:
                break
            if (time.monotonic() - start) >= max_seconds:
                break

    return chunks


async def _collect_until_silence(
    source,
    *,
    sample_rate: int,
    max_seconds: float,
    min_seconds: float,
    silence_seconds: float,
    silence_threshold: float,
) -> list[bytes]:
    reader = getattr(source, "read_chunks", None)
    if not callable(reader):
        raise AttributeError(f"{type(source).__name__} has no read_chunks method")

    stream = reader()
    if asyncio.iscoroutine(stream):
        stream = await stream

    chunks: list[bytes] = []
    start = time.monotonic()
    last_voice_time: float | None = None

    async def _handle_item(item) -> bool:
        nonlocal last_voice_time
        now = time.monotonic()
        if (now - start) >= max_seconds:
            return True
        if not item:
            await asyncio.sleep(0.02)
            return False

        pcm = bytes(item)
        chunks.append(pcm)
        if _pcm_rms(pcm) >= silence_threshold:
            last_voice_time = now

        elapsed = now - start
        if (
            elapsed >= min_seconds
            and last_voice_time is not None
            and (now - last_voice_time) >= silence_seconds
        ):
            return True
        return False

    if hasattr(stream, "__aiter__"):
        async for item in stream:
            if await _handle_item(item):
                break
    else:
        for item in stream:
            if await _handle_item(item):
                break

    return chunks


async def _watch_barge_in(
    source,
    stop_event: threading.Event,
    interrupted_event: threading.Event,
    speaker,
    *,
    grace_seconds: float,
    threshold: float,
    min_hits: int,
    debug: bool = False,
) -> None:
    reader = getattr(source, "read_chunks", None)
    if not callable(reader):
        return

    stream = reader()
    if asyncio.iscoroutine(stream):
        stream = await stream

    start = time.monotonic()
    hits = 0

    async def _check_item(item) -> bool:
        nonlocal hits
        if stop_event.is_set():
            return True
        if not item:
            await asyncio.sleep(0.02)
            return False
        if (time.monotonic() - start) < grace_seconds:
            return False

        rms = _pcm_rms(bytes(item))
        if rms >= threshold:
            hits += 1
        else:
            hits = 0

        if hits >= min_hits:
            interrupted_event.set()
            stop_fn = getattr(speaker, "stop", None)
            if callable(stop_fn):
                try:
                    res = stop_fn()
                    if asyncio.iscoroutine(res):
                        await res
                except Exception as exc:
                    if debug:
                        print(f"[barge-in speaker.stop error: {exc}]")
            return True
        return False

    try:
        if hasattr(stream, "__aiter__"):
            async for item in stream:
                if await _check_item(item):
                    break
        else:
            for item in stream:
                if await _check_item(item):
                    break
    except Exception as exc:
        if debug and not stop_event.is_set():
            print(f"[barge-in monitor error: {exc}]")


class _BackgroundLoopRunner:
    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._ready.wait()

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        self._loop.run_forever()

    def run(self, coro):
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()

    def submit(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop)


_AUDIO_LOOP = _BackgroundLoopRunner()


def start_barge_in_monitor(
    source,
    speaker,
    *,
    grace_seconds: float = 0.35,
    threshold: float = 550.0,
    min_hits: int = 2,
    debug: bool = False,
):
    stop_event = threading.Event()
    interrupted_event = threading.Event()
    future = _AUDIO_LOOP.submit(
        _watch_barge_in(
            source,
            stop_event,
            interrupted_event,
            speaker,
            grace_seconds=grace_seconds,
            threshold=threshold,
            min_hits=min_hits,
            debug=debug,
        )
    )
    return stop_event, interrupted_event, future


class WhisperTranscriber:
    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        sample_rate: int = 16000,
    ) -> None:
        from faster_whisper import WhisperModel

        self.sample_rate = sample_rate
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe_pcm(self, pcm_bytes: bytes) -> str:
        if not pcm_bytes:
            return ""
        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        segments, _ = self.model.transcribe(audio, beam_size=1)
        return " ".join(seg.text.strip() for seg in segments).strip()

    def transcribe_stream(self, source, seconds: float = 4.0) -> str:
        target_bytes = int(self.sample_rate * 2 * seconds)
        chunks = _AUDIO_LOOP.run(
            _collect_stream_chunks(
                source,
                max_seconds=seconds + 2.0,
                target_bytes=target_bytes,
            )
        )
        return self.transcribe_pcm(b"".join(chunks))

    def transcribe_until_silence(
        self,
        source,
        *,
        max_seconds: float = 10.0,
        min_seconds: float = 0.6,
        silence_seconds: float = 0.85,
        silence_threshold: float = 350.0,
    ) -> str:
        chunks = _AUDIO_LOOP.run(
            _collect_until_silence(
                source,
                sample_rate=self.sample_rate,
                max_seconds=max_seconds,
                min_seconds=min_seconds,
                silence_seconds=silence_seconds,
                silence_threshold=silence_threshold,
            )
        )
        bytes_per_sec = self.sample_rate * 2
        total_bytes = sum(len(c) for c in chunks)
        if total_bytes < int(bytes_per_sec * 0.35):
            return ""
        return self.transcribe_pcm(b"".join(chunks))
