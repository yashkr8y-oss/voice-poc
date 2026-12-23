import os
from google import genai


class GeminiReplyGenerator:
    def __init__(
    self,
    model: str = "gemini-3.5-flash-lite",
    system_instruction: str = (
        "You are a concise voice assistant on a phone call. "
        "Reply in 1-2 short, natural sentences without markdown or bullet points."
    ),
) -> None:

        api_key = os.getenv("GEMINI_API_KEY")
        self.client = genai.Client(api_key=api_key) if api_key else genai.Client()
        self.model = model
        self.system_instruction = system_instruction

    def reply(self, user_text: str, history: list[dict[str, str]] | None = None) -> str:
        text = user_text.strip()
        if not text:
            return ""

        contents: list[str] = []
        if history:
            for turn in history[-6:]:
                role = turn.get("role", "user")
                content = turn.get("content", "").strip()
                if content:
                    contents.append(f"{role}: {content}")
        contents.append(f"user: {text}")

        response = self.client.models.generate_content(
            model=self.model,
            contents="\n".join(contents),
            config={"system_instruction": self.system_instruction},
        )
        return (response.text or "").strip()

