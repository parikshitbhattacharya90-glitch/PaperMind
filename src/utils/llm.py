from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from huggingface_hub import InferenceClient

from src.config.env import load_environment
from src.config.parameters import LLM_MAX_TOKENS, LLM_RETRIES, LLM_TEMPERATURE
from src.config.settings import GEMINI_MODEL_NAME, HF_FALLBACK_MODEL_REPO_IDS, HF_MODEL_REPO_ID
from src.utils.logger import get_logger


load_environment()
logger = get_logger(__name__)


SYSTEM_PROMPT = (
    "You are a concise document assistant. Follow the user's context instructions exactly. "
    "If asked to use only provided context, do not use outside knowledge."
)


@dataclass
class GeminiLLM:
    api_key: str
    model: str = GEMINI_MODEL_NAME

    def invoke(self, prompt: str) -> str:
        last_error: Exception | None = None
        model_name = quote(self.model, safe="")
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={self.api_key}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": LLM_TEMPERATURE,
                "maxOutputTokens": LLM_MAX_TOKENS,
            },
        }

        for attempt in range(LLM_RETRIES):
            try:
                request = Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(request, timeout=45) as response:
                    data = json.loads(response.read().decode("utf-8"))

                parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                content = "".join(part.get("text", "") for part in parts).strip()
                if content:
                    return content
                last_error = RuntimeError("Gemini returned an empty response.")
            except HTTPError as exc:
                body = exc.read().decode("utf-8", errors="ignore")
                last_error = RuntimeError(f"Gemini HTTP {exc.code}: {body}")
            except (URLError, TimeoutError, json.JSONDecodeError, KeyError, IndexError) as exc:
                last_error = exc

            time.sleep(0.75 * (attempt + 1))

        raise RuntimeError(f"Gemini failed after {LLM_RETRIES} attempts. Last error: {last_error}")


@dataclass
class HuggingFaceHostedLLM:
    models: list[str]

    def __post_init__(self) -> None:
        self.clients = {model: InferenceClient(model=model) for model in self.models}

    def invoke(self, prompt: str) -> str:
        last_error: Exception | None = None
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        for model, client in self.clients.items():
            for attempt in range(LLM_RETRIES):
                try:
                    response = client.chat_completion(
                        messages=messages,
                        max_tokens=LLM_MAX_TOKENS,
                        temperature=LLM_TEMPERATURE,
                    )
                    content = response.choices[0].message.content
                    if content and content.strip():
                        if model != self.models[0]:
                            logger.info("HuggingFace model fallback succeeded with %s", model)
                        return content.strip()
                    last_error = RuntimeError(f"{model} returned an empty response.")
                except Exception as exc:
                    last_error = exc

                time.sleep(0.75 * (attempt + 1))

        raise RuntimeError(
            "All HuggingFace hosted models failed after "
            f"{LLM_RETRIES} attempts each. Last error: {last_error}"
        )


@dataclass
class MockLLM:
    reason: str = "HuggingFace API unavailable"

    def invoke(self, prompt: str) -> str:
        lower_prompt = prompt.lower()
        if "context:" in lower_prompt and "question:" in lower_prompt:
            return (
                "Mock answer: HuggingFace is unavailable, but retrieval completed. "
                "Use a HuggingFace API token for generated answers from the retrieved context."
            )
        if "summary" in lower_prompt or "summarize" in lower_prompt:
            return (
                "Mock summary: the external LLM is unavailable, but the document was "
                "processed successfully. The hosted HuggingFace generation endpoint did not return output."
            )
        return (
            "Mock answer: the external LLM is unavailable. The app retrieved context, "
            "but could not generate a grounded answer."
        )


@lru_cache(maxsize=1)
def create_llm():
    gemini_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if gemini_api_key:
        logger.info("Using Gemini LLM provider with model %s", GEMINI_MODEL_NAME)
        return GeminiLLM(api_key=gemini_api_key)

    try:
        models = [HF_MODEL_REPO_ID, *HF_FALLBACK_MODEL_REPO_IDS]
        deduped_models = list(dict.fromkeys(models))
        return HuggingFaceHostedLLM(models=deduped_models)
    except Exception as exc:
        logger.warning("Using mock LLM because HuggingFace hosted initialization failed: %s", exc)
        return MockLLM(str(exc))


def invoke_llm(llm: GeminiLLM | HuggingFaceHostedLLM | MockLLM, prompt: str) -> str:
    try:
        response = llm.invoke(prompt)
        return str(response).strip()
    except Exception as exc:
        logger.warning("LLM call failed, falling back to mock response: %s", exc)
        return MockLLM(str(exc)).invoke(prompt)
