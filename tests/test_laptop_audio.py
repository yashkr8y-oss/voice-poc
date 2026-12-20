import asyncio
from audio.laptop import LaptopMicSource, LaptopSpeakerSink


async def main() -> None:
    mic = LaptopMicSource()
    spk = LaptopSpeakerSink()
    print("Speak for 3s (use headphones to avoid feedback)...")

    async def loop() -> None:
        async for chunk in mic.read_chunks():
            await spk.write_chunk(chunk)

    try:
        await asyncio.wait_for(loop(), timeout=3.0)
    except asyncio.TimeoutError:
        pass
    finally:
        await mic.close()
        await spk.close()
    print("Loopback test finished.")


if __name__ == "__main__":
    asyncio.run(main())
