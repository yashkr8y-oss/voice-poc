from dataclasses import dataclass
from typing import AsyncIterator, Protocol, runtime_checkable


@dataclass(frozen=True)
class AudioFormat:
    sample_rate: int       # e.g., 16000 (mSBC) or 8000 (CVSD)
    channels: int = 1        # mono for telephony
    sample_width: int = 2    # 2 bytes = 16-bit PCM


@runtime_checkable
class AudioSource(Protocol):
    format: AudioFormat

    async def read_chunks(self) -> AsyncIterator[bytes]:
        ...

    async def close(self) -> None:
        ...


@runtime_checkable
class AudioSink(Protocol):
    format: AudioFormat

    async def write_chunk(self, chunk: bytes) -> None:
        ...

    async def stop(self) -> None:
        """Immediate barge-in cut-off hook for on_interrupt()."""
        ...

    async def close(self) -> None:
        ...
