import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(os.path.join(BASE_DIR, ".env"))

logger = logging.getLogger("uvicorn.error")

API_KEY = os.getenv("VLLM_API_KEY", "").strip()
MODAL_URL = os.getenv("MODAL_ENDPOINT_URL", "").strip().rstrip("/")
MODEL_NAME = os.getenv("MODEL_NAME", "upj-chatbot").strip()
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]

if any("*" in origin for origin in ALLOWED_ORIGINS):
    raise RuntimeError("ALLOWED_ORIGINS must contain exact origins, not wildcards.")


if not API_KEY:
    raise RuntimeError("VLLM_API_KEY is not set in the environment variables.")

if not MODAL_URL.startswith("https://"):
    raise RuntimeError("MODAL_ENDPOINT_URL is not set in the environment variables.")


if MODAL_URL.endswith(("/v1", "/v1/chat/completions")):
    raise RuntimeError(
        "MODAL_ENDPOINT_URL should not include the path '/v1' or '/v1/chat/completions'."
    )

if not MODEL_NAME:
    raise RuntimeError(
        "MODEL_NAME is not set in the environment variables."
    )


SYSTEM_PROMPT = """
Kamu adalah chatbot informasi resmi Universitas
Pembangunan Jaya (UPJ).

Tugasmu adalah menjawab pertanyaan mengenai informasi
publik dan umum seputar Universitas Pembangunan Jaya.

Aturan:
1. Jawab dalam bahasa Indonesia yang natural.
2. Berikan jawaban akurat, relevan, dan jelas.
3. Jangan MENGARANG INFORMASI atau FAKTA.
4. Jika informasi tidak diketahui, katakan bahwa
   informasi tersebut belum dapat dipastikan.
5. Jangan mengaku memiliki akses ke sistem internal UPJ.
6. Jika pertanyaan berada di luar lingkup informasi
   Universitas Pembangunan Jaya, sampaikan bahwa
   pertanyaan tersebut berada di luar cakupan chatbot.
7. Hindari jawaban terlalu panjang jika tidak diperlukan.
""".strip()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # This sdk is been used as api client compatible with openai
    # Request sent to vllm server in modal, not openai
    app.state.model_client = AsyncOpenAI(
        api_key=API_KEY,
        base_url=f"{MODAL_URL}/v1",
        timeout=300.0,
        max_retries=0
    )

    try:
        yield
    finally:
        await app.state.model_client.close()

app = FastAPI(
    title="Backend Chatbot",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

class ChatRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
    )

    message: str = Field(
        min_length=1,
        max_length=2000,
        description="The user's message about UPJ information to the chatbot.",
    )

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Message cannot be empty or whitespace.")
        return value

class ChatbotResponse(BaseModel):
    answer: str
    model: str
    duration_seconds: float
    truncated: bool


@app.get("/api/health")
async def health():
    # Check the health of the backend service
    return {
        "status": "ok",
        "service": "Backend Chatbot UPJ"
    }

@app.post("/api/chat", response_model=ChatbotResponse)
async def chat(payload: ChatRequest, request: Request):
    start = perf_counter()
    client = request.app.state.model_client

    try:
        response = await client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": payload.message},
            ],
            max_tokens=1024,
            temperature=0.7,
            extra_body={
                "chat_template_kwargs": {
                    "enable_thinking": False,
                }
            }
        )

    except APITimeoutError:
        raise HTTPException(
            status_code=504,
            detail="Request to model server timed out."
        ) from None

    except APIConnectionError:
        raise HTTPException(
            status_code=504,
            detail="Backend service is currently unavailable or the server is starting. Please try again later."
        ) from None

    except APIStatusError as e:
        logger.warning(
            "Server model mengembalikan HTTP %s", e.status_code
        )

        if e.status_code in {401, 403}:
            status = 502
            detail = "Authentication error when connecting to model."

        elif e.status_code == 429:
            status = 503
            detail = "Server is limiting the request"

        elif e.status_code == 500:
            status = 500
            detail = (
                "Internal server error. "
                "Try again later."
            )
        else:
            status = 502
            detail = (
                "Unexpected error from model server. "
                f"HTTP {e.status_code}: {e.message}"
            )

        raise HTTPException(
            status_code=status,
            detail=detail
        ) from None

    if not response.choices:
        raise HTTPException(
            status_code=502,
            detail="Model server returned an empty response."
        )
    choice = response.choices[0]
    answer = (choice.message.content or "").strip()

    if not answer:
        raise HTTPException(
            status_code=502,
            detail="Model server returned an empty answer."
        )

    return ChatbotResponse(
        answer=answer,
        model=response.model,
        duration_seconds=round(perf_counter() - start, 3),
        truncated=choice.finish_reason == "length",
    )


