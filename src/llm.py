import requests
from src.config import Config

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"


class OpenRouterClient:
    """
    Isolated OpenRouter LLM client using standard HTTP requests.

    Supports any OpenRouter model (configurable via OPENROUTER_MODEL env var).
    API key is read from OPENROUTER_API_KEY — never hard-coded or logged.

    Error handling covers:
    - 401 Invalid/expired API key
    - 429 Rate limit exceeded
    - Timeout (45 seconds)
    - Empty or null content in response
    - Network connectivity errors
    """

    def __init__(self, config: Config):
        self.config = config

    def generate_answer(self, system_prompt: str, user_prompt: str) -> str:
        """
        Send a chat prompt to the OpenRouter API and return the text response.
        Temperature is set to 0.0 for maximum factual adherence.
        """
        self.config.validate_for_query()

        headers = {
            "Authorization": f"Bearer {self.config.OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            # Required headers for OpenRouter free tier identification
            "HTTP-Referer": "https://github.com/rag-assignment",
            "X-Title": "PDF RAG System",
        }

        payload = {
            "model": self.config.OPENROUTER_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,  # Zero temperature for deterministic, factual responses
        }

        try:
            response = requests.post(
                OPENROUTER_API_URL,
                headers=headers,
                json=payload,
                timeout=45.0,
            )

            if response.status_code == 401:
                raise RuntimeError(
                    "OpenRouter authentication failed: Invalid or expired OPENROUTER_API_KEY."
                )
            elif response.status_code == 429:
                raise RuntimeError(
                    "OpenRouter rate limit exceeded. Please wait a moment and try again."
                )
            elif response.status_code != 200:
                raise RuntimeError(
                    f"OpenRouter returned HTTP {response.status_code}: {response.text[:200]}"
                )

            data = response.json()

            choices = data.get("choices")
            if not choices:
                raise RuntimeError("OpenRouter returned an empty choices list.")

            # Some models can return content: null on edge cases — guard explicitly
            content = choices[0].get("message", {}).get("content")
            if content is None:
                raise RuntimeError(
                    "OpenRouter returned null content. "
                    "The model may have refused to respond or hit a safety filter."
                )

            return content.strip()

        except requests.exceptions.Timeout:
            raise RuntimeError("OpenRouter API request timed out after 45 seconds.")
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Network error while connecting to OpenRouter: {e}") from e
