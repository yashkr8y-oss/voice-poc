import asyncio
from typing import AsyncIterator

import numpy as np
import sounddevice as sd

from audio.base import AudioFormat


class LaptopMicSource:
    """Reads live PCM audio from the laptop microphone."""

    def __init__(self, fmt: AudioFormat = AudioFormat(sample_rate=16000), block_ms: int = 30):
        self.format = fmt
        self.block_frames = int(fmt.sample_rate * block_ms / 1000)
        self._queue: asyncio.Queue[bytes] = asyncio.Queue()
        self._stream: sd.InputStream | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    async def read_chunks(self) -> AsyncIterator[bytes]:
        self._loop = asyncio.get_running_loop()

        def _callback(indata, frames, time_info, status):
            # Convert float32 [-1, 1] mic samples to 16-bit PCM bytes
            pcm16 = (np.clip(indata, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
            if self._loop and not self._loop.is_closed():
                self._loop.call_soon_threadsafe(self._queue.put_nowait, pcm16)

        self._stream = sd.InputStream(
            samplerate=self.format.sample_rate,
            channels=self.format.channels,
            dtype="float32",
            blocksize=self.block_frames,
            callback=_callback,
        )
        self._stream.start()
        try:
            while True:
                yield await self._queue.get()
        finally:
            await self.close()

    async def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None


class LaptopSpeakerSink:
    """Plays 16-bit PCM audio chunks through the laptop speaker."""

    def __init__(self, fmt: AudioFormat = AudioFormat(sample_rate=16000)):
        self.format = fmt
        self._stream = sd.OutputStream(
            samplerate=fmt.sample_rate,
            channels=fmt.channels,
            dtype="int16",
        )
        self._stream.start()

    async def write_chunk(self, chunk: bytes) -> None:
        audio = np.frombuffer(chunk, dtype=np.int16).reshape(-1, self.format.channels)
        self._stream.write(audio)

    async def stop(self) -> None:
        """Immediate barge-in cut-off."""
        self._stream.abort()
        self._stream.start()

    async def close(self) -> None:
        self._stream.stop()
        self._stream.close()
