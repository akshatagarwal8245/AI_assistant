"""FastAPI backend for Aria: audio -> text -> agent -> speech."""
import asyncio
import base64
import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse
from langchain.messages import AIMessage, HumanMessage
from openai import BadRequestError, OpenAIError

from voice_notion_ag.agent import build_agent
from voice_notion_ag.speech_to_text import transcribe_audio
from voice_notion_ag.text_to_speech import synthesize_speech_1

# Configure only this logger. Never log transcripts or replies (private data).
logger = logging.getLogger("aria.server")
logger.setLevel(logging.INFO)
logger.addHandler(logging.StreamHandler())

INDEX = Path(__file__).parent / "static" / "index.html"
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # OpenAI upload limit
SUFFIXES = {".webm", ".mp4", ".m4a", ".wav", ".mp3", ".ogg"}
AGENT_TIMEOUT = 120
SPEECH_TIMEOUT = 60
HISTORY_LIMIT = 10  # messages kept (5 exchanges)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent = await build_agent()
    app.state.history = []  # single local user
    app.state.lock = asyncio.Lock()  # one request at a time
    logger.info("Aria is ready")
    yield


app = FastAPI(title="Aria", lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


@app.get("/")
async def index():
    return FileResponse(INDEX)


@app.get("/health")
async def health():
    return {"status": "ok"}


async def save_upload(audio: UploadFile) -> str:
    data = await audio.read(MAX_AUDIO_BYTES + 1)
    if not data:
        raise HTTPException(400, "The recording is empty. Try again.")
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "The recording is too long.")

    suffix = Path(audio.filename or "").suffix.lower()
    if suffix not in SUFFIXES:
        suffix = ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
    return tmp.name


async def transcribe(audio: UploadFile) -> str:
    path = await save_upload(audio)
    try:
        text = await asyncio.wait_for(
            asyncio.to_thread(transcribe_audio, path), SPEECH_TIMEOUT
        )
    except BadRequestError:
        raise HTTPException(400, "Clip too short or unclear. Try again.")
    except (OpenAIError, TimeoutError):
        logger.exception("Transcription failed")
        raise HTTPException(502, "Speech service failed. Try again.")
    finally:
        try:
            os.unlink(path)
        except OSError:
            logger.warning("Could not delete temp file %s", path)

    if not text:
        raise HTTPException(400, "No speech heard. Try again.")
    return text


async def run_agent(state, text: str) -> str:
    message = HumanMessage(content=text)
    try:
        result = await asyncio.wait_for(
            state.agent.ainvoke({"messages": state.history + [message]}),
            AGENT_TIMEOUT,
        )
    except TimeoutError:
        logger.error("Agent timed out")
        raise HTTPException(
            504, "That took too long. Check Gmail or Notion before retrying."
        )
    except Exception:
        logger.exception("Agent failed")
        raise HTTPException(502, "The assistant failed. Check the terminal.")

    reply = result["messages"][-1].text
    state.history.extend([message, AIMessage(content=reply)])
    del state.history[:-HISTORY_LIMIT]
    return reply


async def speak(text: str) -> str | None:
    """Return base64 WAV, or None so the text reply still reaches the user."""
    try:
        speech = await asyncio.wait_for(
            asyncio.to_thread(synthesize_speech_1, text), SPEECH_TIMEOUT
        )
        return base64.b64encode(speech).decode("ascii")
    except Exception:
        logger.exception("Text-to-speech failed")
        return None


@app.post("/api/voice")
async def voice(
    request: Request,
    audio: UploadFile = File(...),
    x_aria: str | None = Header(None),
):
    # Browsers block other websites from sending this custom header.
    if x_aria != "1":
        raise HTTPException(403, "Request blocked.")

    state = request.app.state
    if state.lock.locked():
        raise HTTPException(429, "Still working on your last request.")
    async with state.lock:
        transcript = await transcribe(audio)
        reply = await run_agent(state, transcript)
        return {"transcript": transcript, "reply": reply, "audio": await speak(reply)}