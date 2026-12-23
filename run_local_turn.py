from audio.laptop import LaptopMicSource, LaptopSpeakerSink
from pipeline.llm import GeminiReplyGenerator
from pipeline.stt import WhisperTranscriber
from pipeline.tts import EdgeTTSSpeaker


def main() -> None:
    mic = LaptopMicSource()
    speaker = LaptopSpeakerSink()
    stt = WhisperTranscriber(model_size="base", device="cpu", compute_type="int8")
    llm = GeminiReplyGenerator(model="gemini-3.5-flash-lite")
    tts = EdgeTTSSpeaker()

    history: list[dict[str, str]] = []

    print("Listening for ~4 seconds... speak now.")
    user_text = stt.transcribe_stream(mic, seconds=4.0)
    print(f"You said: {user_text or '(nothing detected)'}")
    if not user_text:
        return

    reply_text = llm.reply(user_text, history=history)
    print(f"Gemini: {reply_text}")
    if not reply_text:
        return

    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": reply_text})

    tts.speak(reply_text, speaker)


if __name__ == "__main__":
    main()
