"""Enterprise LLM Client — Google GenAI SDK integration.

Provides a production-grade interface to Gemini models with:
- Lazy singleton client initialisation
- Exponential backoff retry on transient failures
- Token usage tracking and cost estimation
- Structured logging with request-level correlation IDs
- Configurable model name, credentials path, and cost rates

No hardcoded paths or magic numbers.
"""

import os
import time
import socket
import logging
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from google import genai
from google.genai import types

import grpc
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    RetryError,
)
from google.api_core import exceptions as gax

try:
    import contextvars
    request_id_ctx = contextvars.ContextVar("request_id", default="system")
except ImportError:
    class DummyContext:
        def get(self, default=None): return default
    request_id_ctx = DummyContext()


# --------------------------------------------------------------------------- #
# Metrics container
# --------------------------------------------------------------------------- #

@dataclass
class Metrics:
    """Token usage and latency metrics from a single LLM call."""
    latency_ms: int
    prompt_tokens: int
    response_tokens: int
    cost_usd: float
    tokens_per_sec: float = 0.0


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #

logger = logging.getLogger("llm_client")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)


# --------------------------------------------------------------------------- #
# Client Singleton
# --------------------------------------------------------------------------- #

_GENAI_CLIENT: Optional[genai.Client] = None


def _resolve_credentials_path() -> Optional[str]:
    """Resolve credentials path from env var or project-relative fallback.

    Priority order:
    1. GOOGLE_APPLICATION_CREDENTIALS env var (if already set)
    2. SERVICE_KEY_PATH env var (custom)
    3. Project-relative service_key.json (auto-detected)
    """
    # 1. Already set in environment
    if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        return os.environ["GOOGLE_APPLICATION_CREDENTIALS"]

    # 2. Custom env var
    if os.environ.get("SERVICE_KEY_PATH"):
        return os.environ["SERVICE_KEY_PATH"]

    # 3. Project-relative (this file is at src/agents/llm_client.py)
    project_root = Path(__file__).resolve().parents[2]
    candidate = project_root / "service_key.json"
    if candidate.exists():
        return str(candidate)

    return None


def _get_genai_client() -> genai.Client:
    """Returns a lazily initialised Google GenAI Client."""
    global _GENAI_CLIENT

    # DNS resolver for gRPC
    os.environ.setdefault("GRPC_DNS_RESOLVER", "native")

    # Resolve credentials
    creds_path = _resolve_credentials_path()
    if creds_path and os.path.exists(creds_path):
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = creds_path
        logger.info(f"Loaded credentials from {creds_path}")

    if _GENAI_CLIENT is None:
        if os.environ.get("GEMINI_API_KEY"):
            _GENAI_CLIENT = genai.Client()
            logger.info("Google GenAI Client initialised via GEMINI_API_KEY")
        else:
            _GENAI_CLIENT = genai.Client(
                vertexai=True,
                project=os.environ.get("GCP_PROJECT_ID"),
                location=os.environ.get("GCP_LOCATION", "us-central1"),
            )
            logger.info("Google GenAI Client (Vertex) initialised")

    return _GENAI_CLIENT


# --------------------------------------------------------------------------- #
# Token extraction
# --------------------------------------------------------------------------- #

def _extract_token_usage(response) -> Tuple[int, int]:
    """Extracts prompt and response token counts from the GenAI response."""
    u = getattr(response, "usage_metadata", None)
    if not u:
        return 0, 0
    pt = getattr(u, "prompt_token_count", 0) or 0
    rt = getattr(u, "candidates_token_count", 0) or 0
    return int(pt), int(rt)


# --------------------------------------------------------------------------- #
# Cost estimation
# --------------------------------------------------------------------------- #

# Configurable via environment (per 1K tokens)
_INPUT_COST_PER_1K = float(os.environ.get("LLM_INPUT_COST_PER_1K", "0.00125"))
_OUTPUT_COST_PER_1K = float(os.environ.get("LLM_OUTPUT_COST_PER_1K", "0.005"))


def _estimate_cost(prompt_tokens: int, response_tokens: int) -> float:
    """Estimate USD cost based on configurable rates."""
    return round(
        (prompt_tokens / 1000.0) * _INPUT_COST_PER_1K
        + (response_tokens / 1000.0) * _OUTPUT_COST_PER_1K,
        6,
    )


# --------------------------------------------------------------------------- #
# Retry-wrapped generation
# --------------------------------------------------------------------------- #

_RETRY_EXC = (
    gax.ServiceUnavailable,
    gax.DeadlineExceeded,
    gax.InternalServerError,
    gax.Aborted,
    grpc.RpcError,
    socket.gaierror,
)


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.6, min=0.6, max=10),
    retry=retry_if_exception_type(_RETRY_EXC),
)
def _generate_with_retry(
    client: genai.Client,
    model_name: str,
    prompt: str,
    config: types.GenerateContentConfig,
):
    rid = request_id_ctx.get("system")
    logger.debug("LLM request started", extra={"request_id": rid, "model": model_name})

    return client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=config,
    )


# --------------------------------------------------------------------------- #
# Public invoke API
# --------------------------------------------------------------------------- #

def invoke(
    prompt: str,
    system_instruction: Optional[str] = None,
    *,
    temperature: float = 0.2,
    max_output_tokens: int = 8192,
) -> Tuple[str, Metrics]:
    """Blocking inference call using the Google GenAI SDK.

    Parameters
    ----------
    prompt : str
        User prompt contents.
    system_instruction : str, optional
        System-level instruction.
    temperature : float
        Sampling temperature (0 = deterministic, 1 = creative).
    max_output_tokens : int
        Maximum output token limit.

    Returns
    -------
    (text, Metrics)
    """
    rid = request_id_ctx.get("system")
    client = _get_genai_client()

    model_name = os.environ.get("MODEL_NAME", "gemini-2.5-pro")

    safety_settings = [
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
            threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        ),
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
            threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        ),
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
            threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        ),
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
            threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        ),
    ]

    config = types.GenerateContentConfig(
        response_mime_type="text/plain",
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        candidate_count=1,
        system_instruction=system_instruction,
        safety_settings=safety_settings,
    )

    t0 = time.perf_counter()
    try:
        response = _generate_with_retry(client, model_name, prompt, config)

        latency_s = time.perf_counter() - t0
        latency_ms = int(latency_s * 1000)

        prompt_tokens, response_tokens = _extract_token_usage(response)
        cost = _estimate_cost(prompt_tokens, response_tokens)

        throughput = round((prompt_tokens + response_tokens) / max(latency_s, 0.001), 2)
        metrics = Metrics(latency_ms, prompt_tokens, response_tokens, cost, throughput)

        logger.info(
            "LLM CALL SUCCESS",
            extra={
                "request_id": rid,
                "model": model_name,
                "latency_ms": latency_ms,
                "tokens_per_sec": throughput,
                "cost_usd": cost,
            },
        )
        return response.text, metrics

    except RetryError as rexc:
        logger.error(f"LLM RETRY EXHAUSTED: {rexc}")
        raise
    except Exception as e:
        logger.error(f"LLM CALL FAILED: {e}")
        raise