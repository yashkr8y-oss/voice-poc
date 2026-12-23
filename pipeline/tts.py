import asyncio
import io
import re
import threading
import av
import edge_tts


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+|\n+")


def split_sentences(text: str, *, min_chars: int = 18) -> list[str]:
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return []
    raw = [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]
    merged: list[str] = []
    for part in raw:
        if merged and len(merged[-1]) < min_chars:
            merged[-1] = f"{merged[-1]} {part}".strip()
        else:
            merged.append(part)
    return merged


class _TTSLoopRunner:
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
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()


_TTS_LOOP = _TTSLoopRunner()


class EdgeTTSSpeaker:
    def __init__(self, voice: str = "en-US-AriaNeural", sample_rate: int = 16000) -> None:
        self.voice = voice
        self.sample_rate = sample_rate

    async def _synthesize_mp3(self, text: str) -> bytes:
        communicate = edge_tts.Communicate(text, self.voice)
        buf = bytearray()
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                buf.extend(chunk["data"])
        return bytes(buf)

    def _mp3_to_pcm_chunks(self, mp3_bytes: bytes, chunk_bytes: int = 3200):
        if not mp3_bytes:
            return
        container = av.open(io.BytesIO(mp3_bytes), format="mp3")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=self.sample_rate)
        for frame in container.decode(audio=0):
            for out_frame in resampler.resample(frame):
                pcm = out_frame.to_ndarray().tobytes()
                for i in range(0, len(pcm), chunk_bytes):
                    yield pcm[i : i + chunk_bytes]
        for out_frame in resampler.resample(None):
            pcm = out_frame.to_ndarray().tobytes()
            for i in range(0, len(pcm), chunk_bytes):
                yield pcm[i : i + chunk_bytes]

    def synthesize_chunks(self, text: str) -> list[bytes]:
        cleaned = (text or "").strip()
        if not cleaned:
            return []
        mp3_bytes = _TTS_LOOP.run(self._synthesize_mp3(cleaned))
        return list(self._mp3_to_pcm_chunks(mp3_bytes))

    def speak(self, text: str, speaker, *, cancel_event: threading.Event | None = None) -> bool:
        for pcm in self.synthesize_chunks(text):
            if cancel_event is not None and cancel_event.is_set():
                return False
            write_fn = getattr(speaker, "write_chunk", None)
            if callable(write_fn):
                res = write_fn(pcm)
                if asyncio.iscoroutine(res):
                    _TTS_LOOP.run(res)
            if cancel_event is not None and cancel_event.is_set():
                return False
        return True

    def speak_sentences(
        self,
        text: str,
        speaker,
        *,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        sentences = split_sentences(text)
        if not sentences:
            return True
        for sentence in sentences:
            if cancel_event is not None and cancel_event.is_set():
                return False
            completed = self.speak(sentence, speaker, cancel_event=cancel_event)
            if not completed:
                return False
        return True
