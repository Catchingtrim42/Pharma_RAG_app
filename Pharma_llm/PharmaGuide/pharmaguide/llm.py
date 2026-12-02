"""Gemini wrapper. If no API key is configured the app falls back to extractive answers."""
from .config import GEMINI_API_KEY, GEMINI_MODEL


class LLMError(RuntimeError):
    pass


class GeminiLLM:
    def __init__(self, api_key: str = GEMINI_API_KEY, model: str = GEMINI_MODEL):
        self.model = model
        self.client = None
        if api_key:
            try:
                from google import genai

                self.client = genai.Client(api_key=api_key)
            except Exception:
                self.client = None

    @property
    def available(self) -> bool:
        return self.client is not None

    def generate(self, system: str, user: str, temperature: float = 0.1) -> str:
        if not self.available:
            raise LLMError("No LLM configured")
        try:
            from google.genai import types

            resp = self.client.models.generate_content(
                model=self.model, contents=user,
                config=types.GenerateContentConfig(system_instruction=system, temperature=temperature))
            return (resp.text or "").strip()
        except Exception as exc:  # network, quota, safety, ...
            raise LLMError(str(exc)) from exc
