import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from audio.laptop import LaptopMicSource, LaptopSpeakerSink
from pipeline.llm import GeminiReplyGenerator
from pipeline.stt import WhisperTranscriber, start_barge_in_monitor
from pipeline.tts import EdgeTTSSpeaker


EXIT_PHRASES = {"bye", "goodbye", "exit", "quit", "stop call", "hang up"}
BARGE_IN_THRESHOLD = 550.0


def _is_exit(text: str) -> bool:
    cleaned = "".join(ch for ch in text.lower() if ch.isalnum() or ch.isspace()).strip()
    return cleaned in EXIT_PHRASES or any(cleaned.startswith(p + " ") for p in EXIT_PHRASES)


def _create_call_log_path() -> Path:
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return log_dir / f"call_{stamp}.jsonl"


def _append_jsonl(log_path: Path, record: dict) -> None:
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    mic = LaptopMicSource()
    speaker = LaptopSpeakerSink()
    stt = WhisperTranscriber(model_size="base", device="cpu", compute_type="int8")
    llm = GeminiReplyGenerator(model="gemini-3.5-flash-lite")
    tts = EdgeTTSSpeaker()

    log_path = _create_call_log_path()
    history: list[dict[str, str]] = []
    turn = 0
    exit_reason = "completed"

    print(f"Call started. Logging to {log_path}. Say 'goodbye' or press Ctrl+C to end.")
    try:
        while True:
            turn += 1
            print(f"\n[Turn {turn}] Listening (stops after pause)...")
            t_listen_start = time.monotonic()
            user_text = (
                stt.transcribe_until_silence(
                    mic,
                    max_seconds=10.0,
                    silence_seconds=0.85,
                    silence_threshold=350.0,
                )
                or ""
            ).strip()
            stt_ms = (time.monotonic() - t_listen_start) * 1000.0

            print(f"You: {user_text or '(silence)'}")

            if not user_text:
                _append_jsonl(
                    log_path,
                    {
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "turn": turn,
                        "event": "silence",
                        "user_text": "",
                        "reply_text": "",
                        "stt_ms": round(stt_ms, 1),
                        "llm_ms": 0.0,
                        "tts_ms": 0.0,
                        "interrupted": False,
                    },
                )
                continue

            if _is_exit(user_text):
                exit_reason = "exit_phrase"
                farewell = "Alright, hanging up now. Talk soon."
                print(f"Gemini: {farewell}")
                t_tts_start = time.monotonic()
                tts.speak(farewell, speaker)
                tts_ms = (time.monotonic() - t_tts_start) * 1000.0
                _append_jsonl(
                    log_path,
                    {
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "turn": turn,
                        "event": "exit",
                        "user_text": user_text,
                        "reply_text": farewell,
                        "stt_ms": round(stt_ms, 1),
                        "llm_ms": 0.0,
                        "tts_ms": round(tts_ms, 1),
                        "interrupted": False,
                    },
                )
                break

            t_llm_start = time.monotonic()
            reply_text = (llm.reply(user_text, history=history) or "").strip()
            llm_ms = (time.monotonic() - t_llm_start) * 1000.0
            print(f"Gemini: {reply_text}")
            print(f"[timing] stt={stt_ms:.0f}ms | llm={llm_ms:.0f}ms")

            history.append({"role": "user", "content": user_text})
            history.append({"role": "assistant", "content": reply_text})
            history = history[-12:]

            interrupted_flag = False
            tts_ms = 0.0
            if reply_text:
                stop_monitor, interrupted, monitor_future = start_barge_in_monitor(
                    mic,
                    speaker,
                    grace_seconds=0.35,
                    threshold=BARGE_IN_THRESHOLD,
                    min_hits=2,
                    debug=False,
                )
                t_tts_start = time.monotonic()
                try:
                    completed = tts.speak_sentences(
                        reply_text,
                        speaker,
                        cancel_event=interrupted,
                    )
                finally:
                    tts_ms = (time.monotonic() - t_tts_start) * 1000.0
                    stop_monitor.set()
                    try:
                        monitor_future.result(timeout=1.0)
                    except Exception:
                        pass

                interrupted_flag = (not completed) or interrupted.is_set()
                if interrupted_flag:
                    print("[Interrupted — listening for your next input]")

            _append_jsonl(
                log_path,
                {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "turn": turn,
                    "event": "turn",
                    "user_text": user_text,
                    "reply_text": reply_text,
                    "stt_ms": round(stt_ms, 1),
                    "llm_ms": round(llm_ms, 1),
                    "tts_ms": round(tts_ms, 1),
                    "interrupted": interrupted_flag,
                },
            )
    except KeyboardInterrupt:
        exit_reason = "keyboard_interrupt"
        print("\nCall ended by user.")
    finally:
        _append_jsonl(
            log_path,
            {
                "ts": datetime.now(timezone.utc).isoformat(),
                "event": "call_end",
                "turns": turn,
                "exit_reason": exit_reason,
            },
        )

        async def _cleanup() -> None:
            for obj in (speaker, mic):
                for name in ("stop", "close"):
                    fn = getattr(obj, name, None)
                    if callable(fn):
                        try:
                            res = fn()
                            if asyncio.iscoroutine(res):
                                await res
                        except Exception:
                            pass

        try:
            asyncio.run(_cleanup())
        except Exception:
            pass


if __name__ == "__main__":
    main()
