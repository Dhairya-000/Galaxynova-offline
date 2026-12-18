import os
import io
import re
import json
import asyncio
import random
import logging
import base64
import binascii
import tempfile
import threading
import zipfile
from pathlib import Path
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

# ==================================================
# 1. CONFIGURATION
# ==================================================
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Primary Cloud Provider: Groq
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
GROQ_URL = "https://groq.com"

# Secondary Cloud Fallback: OpenRouter (OpenAI-compatible API)
OPENROUTER_URL = "https://openrouter.ai"
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
OPENROUTER_VISION_MODEL = os.getenv(
    "OPENROUTER_VISION_MODEL",
    OPENROUTER_MODEL
)
OPENROUTER_SITE_URL = os.getenv("OPENROUTER_SITE_URL", "")
OPENROUTER_APP_NAME = os.getenv("OPENROUTER_APP_NAME", "Galaxy Nova AI")

# Offline / Local Backup Provider: Ollama (runs locally on your PC)
USE_LOCAL_OLLAMA = os.getenv("USE_LOCAL_OLLAMA", "true").lower() == "true"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/v1/chat/completions")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "smollm2:135m")

DATABASE_FILE = BASE_DIR / "training_data.json"
MAX_RETRIES_PER_KEY = 2
REQUEST_TIMEOUT = 90
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 30
MAX_PDF_TEXT_CHARS = 80000
MAX_AUDIO_BYTES = 20 * 1024 * 1024  # 20 MB, matching the frontend limit
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "base")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
_whisper_model = None
_whisper_model_lock = threading.Lock()
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("GalaxyNovaAI")

# ==================================================
# 2. LOAD MULTIPLE GROQ & OPENROUTER API KEYS
# ==================================================
API_KEYS = []
for number in range(1, 21):
    key = os.getenv(f"GROQ_API_KEY_{number}")
    if key and key.strip():
        API_KEYS.append(key.strip())

if not API_KEYS:
    key = os.getenv("GROQ_API_KEY")
    if key and key.strip():
        API_KEYS.append(key.strip())

logger.info("Galaxy Nova AI starting")
logger.info("Groq API keys loaded: %s", len(API_KEYS))

OPENROUTER_API_KEYS = []
for number in range(1, 21):
    key = os.getenv(f"OPENROUTER_API_KEY_{number}")
    if key and key.strip():
        OPENROUTER_API_KEYS.append(key.strip())

if not OPENROUTER_API_KEYS:
    key = os.getenv("OPENROUTER_API_KEY")
    if key and key.strip():
        OPENROUTER_API_KEYS.append(key.strip())

logger.info("OpenRouter fallback keys loaded: %s", len(OPENROUTER_API_KEYS))
logger.info("Local Ollama offline backup enabled: %s | Model: %s", USE_LOCAL_OLLAMA, OLLAMA_MODEL)
logger.info("Cloud Text model: %s | Vision model: %s", MODEL, VISION_MODEL)

# ==================================================
# 3. FASTAPI APPLICATION
# ==================================================
app = FastAPI(
    title="Galaxy Nova AI",
    description="Galaxy Nova AI Assistant with cloud AI, local Ollama offline fallback, and PWA downloads",
    version="5.4"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

# ==================================================
# 4. GREETINGS & INSTANT SLASH COMMANDS
# ==================================================
BUILTIN_GREETINGS = {
    "hi": "Hello! 👋 Welcome to Galaxy Nova AI. How can I help you?",
    "hello": "Hey there! 🚀 What would you like to know?",
    "hey": "Hey! How can I assist you today?",
    "hii": "Hii! 😊 Welcome to Galaxy Nova AI!",
    "good morning": "Good morning! ☀️ Have a wonderful day!",
    "good afternoon": "Good afternoon! How can I help you?",
    "good evening": "Good evening! 🌙 What can I do for you?",
    "good night": "Good night! Have a wonderful rest. 🌙",
    "how are you": "I'm doing great! Ready to answer your questions.",
    "who are you": "I'm Galaxy Nova AI, your intelligent AI assistant.",
    "what is your name": "My name is Galaxy Nova AI! 🚀",
    "thanks": "You're welcome! 😊",
    "thank you": "Happy to help!",
    "bye": "Goodbye! See you again on Galaxy Nova AI. 👋",
}

def normalize_text(value):
    value = str(value or "").casefold().strip()
    value = re.sub(r"[^\w\s]", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip()

def is_placeholder(value):
    """Reject template values such as 'answer', 'topic' and 'keywords'."""
    if value is None:
        return True
    if isinstance(value, (list, tuple, set)):
        return not value or all(is_placeholder(item) for item in value)
    cleaned = normalize_text(value)
    return not cleaned or cleaned in {
        "answer", "topic", "category", "keywords", "question",
        "explain topic", "tell me about topic", "your answer here",
        "enter answer here", "placeholder", "todo", "tbd"
    }

def greeting_reply(message: str):
    cleaned = normalize_text(message)
    return GREETINGS.get(cleaned)

def command_reply(message: str):
    """Handle instant slash commands like /model without calling any AI."""
    cmd = str(message or "").strip().lower()
    if cmd in ("/model", "/models", "/status"):
        if API_KEYS:
            active_engine = f"**Groq Cloud (`{MODEL}`)**"
            mode_note = "Online fast mode (auto-falls back to OpenRouter, then local Ollama when offline)."
        elif OPENROUTER_API_KEYS:
            active_engine = f"**OpenRouter Cloud (`{OPENROUTER_MODEL}`)**"
            mode_note = "Online fallback mode (auto-falls back to local Ollama when offline)."
        elif USE_LOCAL_OLLAMA:
            active_engine = f"**Local Ollama (`{OLLAMA_MODEL}`)**"
            mode_note = "100% offline local mode (0 cloud API keys loaded in `.env`)."
        else:
            active_engine = "**None configured**"
            mode_note = "Add a Groq/OpenRouter API key in `.env` or enable local Ollama."

        return (
            f"### 🤖 Active AI Model Status\n\n"
            f"- **Currently Active:** {active_engine}\n"
            f"- **Mode:** {mode_note}\n"
            f"- **Groq Text / Vision:** `{MODEL}` / `{VISION_MODEL}` ({len(API_KEYS)} key(s) loaded)\n"
            f"- **OpenRouter Text / Vision:** `{OPENROUTER_MODEL}` / `{OPENROUTER_VISION_MODEL}` ({len(OPENROUTER_API_KEYS)} key(s) loaded)\n"
            f"- **Local Ollama Backup:** `{OLLAMA_MODEL}` ({'Enabled' if USE_LOCAL_OLLAMA else 'Disabled'})\n"
            f"- **Local Speech-to-Text:** Faster-Whisper (`{WHISPER_MODEL_NAME}`)"
        )
    return None

# ==================================================
# 4B. REAL-TIME CLOCK AND TIME CALCULATOR
# ==================================================
DEFAULT_TIMEZONE = os.getenv("TIMEZONE", "Asia/Kolkata")

TIMEZONE_ALIASES = {
    "india": "Asia/Kolkata",
    "indian": "Asia/Kolkata",
    "mumbai": "Asia/Kolkata",
    "delhi": "Asia/Kolkata",
    "kolkata": "Asia/Kolkata",
    "chennai": "Asia/Kolkata",
    "bengaluru": "Asia/Kolkata",
    "bangalore": "Asia/Kolkata",
    "hyderabad": "Asia/Kolkata",
    "bhopal": "Asia/Kolkata",
    "mandsaur": "Asia/Kolkata",
    "new york": "America/New_York",
    "los angeles": "America/Los_Angeles",
    "san francisco": "America/Los_Angeles",
    "chicago": "America/Chicago",
    "london": "Europe/London",
    "paris": "Europe/Paris",
    "berlin": "Europe/Berlin",
    "rome": "Europe/Rome",
    "dubai": "Asia/Dubai",
    "tokyo": "Asia/Tokyo",
    "singapore": "Asia/Singapore",
    "hong kong": "Asia/Hong_Kong",
    "sydney": "Australia/Sydney",
    "toronto": "America/Toronto",
    "vancouver": "America/Vancouver",
    "auckland": "Pacific/Auckland",
    "utc": "UTC",
    "gmt": "Etc/GMT",
}

def get_timezone(timezone_name):
    """Return a valid timezone, or None if the requested zone is unknown."""
    try:
        return ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError, TypeError):
        return None

def time_reply(message: str):
    """
    Answer real-time clock questions from the server clock, not from the AI model.
    Supports the configured local time and common city time zones.
    Also calculates the time remaining until a stated clock time.
    """
    question = re.sub(r"\s+", " ", message.lower()).strip()
    time_intent = re.search(
        r"\b(time|clock|current time|date today|today's date|today date|what is the date|what day is it|"
        r"how long|how much time|time left|time remaining|until|till)\b",
        question
    )
    if not time_intent:
        return None

    requested_zone = None
    requested_place = None
    for place in sorted(TIMEZONE_ALIASES, key=len, reverse=True):
        if re.search(r"\b" + re.escape(place) + r"\b", question):
            requested_zone = TIMEZONE_ALIASES[place]
            requested_place = place.title()
            break

    if requested_zone is None:
        iana_match = re.search(
            r"\b([A-Za-z_]+/[A-Za-z_]+(?:/[A-Za-z_]+)?)\b", message
        )
        if iana_match:
            candidate = iana_match.group(1)
            if get_timezone(candidate):
                requested_zone = candidate
                requested_place = candidate

    timezone_name = requested_zone or DEFAULT_TIMEZONE
    tz = get_timezone(timezone_name)
    if tz is None:
        logger.error("Invalid TIMEZONE setting: %s", timezone_name)
        timezone_name = "Asia/Kolkata"
        tz = ZoneInfo(timezone_name)

    now = datetime.now(tz)
    place_label = requested_place or timezone_name

    until_match = re.search(
        r"\b(?:until|till|to)\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b",
        question
    )
    if until_match:
        hour = int(until_match.group(1))
        minute = int(until_match.group(2) or 0)
        meridiem = until_match.group(3)
        if 1 <= hour <= 12 and 0 <= minute <= 59:
            hour = hour % 12 + (12 if meridiem == "pm" else 0)
            target = now.replace(
                hour=hour, minute=minute, second=0, microsecond=0
            )
            if target <= now:
                target += timedelta(days=1)
            remaining = target - now
            total_seconds = int(remaining.total_seconds())
            hours, remainder = divmod(total_seconds, 3600)
            minutes, seconds = divmod(remainder, 60)
            return (
                f"Current time in {place_label}: "
                f"{now.strftime('%I:%M:%S %p')} "
                f"({now.strftime('%Y-%m-%d')}).\n"
                f"Time remaining until {target.strftime('%I:%M %p')}: "
                f"{hours} hours, {minutes} minutes and {seconds} seconds."
            )

    if re.search(r"\b(date today|today's date|what day is it)\b", question) and not re.search(r"\btime\b", question):
        return (
            f"Today in {place_label} is "
            f"{now.strftime('%A, %d %B %Y')}."
        )

    return (
        f"The exact current time in {place_label} is "
        f"{now.strftime('%I:%M:%S %p')}.\n"
        f"Date: {now.strftime('%A, %d %B %Y')}.\n"
        f"Time zone: {timezone_name} (UTC{now.strftime('%z')})."
    )

# ==================================================
# 5. LOAD LOCAL TRAINING DATA
# ==================================================
def load_training_data():
    """Load greetings and useful knowledge from training_data.json."""
    if not DATABASE_FILE.exists():
        logger.warning("training_data.json not found at %s", DATABASE_FILE)
        return {}, []

    try:
        with DATABASE_FILE.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if isinstance(data, list):
            raw_greetings, raw_knowledge = {}, data
        elif isinstance(data, dict):
            raw_greetings = data.get("greetings", {})
            raw_knowledge = data.get("knowledge", data.get("entries", data.get("data", [])))
        else:
            logger.warning("Unsupported training_data.json format")
            return {}, []

        greetings = {}
        if isinstance(raw_greetings, dict):
            for phrase, answer in raw_greetings.items():
                key = normalize_text(phrase)
                if key and isinstance(answer, str) and not is_placeholder(answer):
                    greetings[key] = answer.strip()

        knowledge = []
        if isinstance(raw_knowledge, list):
            for entry in raw_knowledge:
                if not isinstance(entry, dict):
                    continue
                answer = entry.get("answer") or entry.get("response") or entry.get("text")
                if not isinstance(answer, str) or is_placeholder(answer):
                    continue
                searchable_values = [
                    entry.get("question", ""), entry.get("topic", ""),
                    entry.get("category", ""), entry.get("title", ""),
                ]
                keywords = entry.get("keywords", [])
                if isinstance(keywords, str):
                    searchable_values.append(keywords)
                elif isinstance(keywords, list):
                    searchable_values.extend(str(item) for item in keywords)
                if not any(not is_placeholder(value) for value in searchable_values):
                    continue
                cleaned_entry = dict(entry)
                cleaned_entry["_answer"] = answer.strip()
                cleaned_entry["_search_text"] = " ".join(
                    str(value) for value in searchable_values if not is_placeholder(value)
                )
                knowledge.append(cleaned_entry)

        logger.info(
            "Training data loaded: %s greetings, %s usable knowledge entries",
            len(greetings), len(knowledge)
        )
        return greetings, knowledge
    except (OSError, json.JSONDecodeError):
        logger.exception("Could not load training_data.json")
        return {}, []
    except Exception:
        logger.exception("Unexpected training data loading error")
        return {}, []

TRAINING_GREETINGS, DATABASE = load_training_data()
GREETINGS = {**BUILTIN_GREETINGS, **TRAINING_GREETINGS}
logger.info("Usable local knowledge entries: %s", len(DATABASE))

STOP_WORDS = {
    "the", "is", "am", "are", "was", "were", "a", "an", "and", "or",
    "but", "to", "of", "in", "on", "at", "for", "with", "what", "who",
    "when", "where", "why", "how", "can", "could", "would", "should",
    "do", "does", "did", "tell", "me", "about", "please", "explain",
    "i", "you", "it", "this", "that", "my", "your", "isnt", "its"
}

def tokenize(text):
    words = re.findall(r"[a-zA-Z0-9]+", str(text).casefold())
    return {word for word in words if len(word) > 1 and word not in STOP_WORDS}

def search_database(question):
    """Return a local answer only when a real training entry is a strong match."""
    question_words = tokenize(question)
    if not question_words:
        return None

    best_answer = None
    best_score = 0.0
    normalized_question = normalize_text(question)

    for entry in DATABASE:
        entry_words = tokenize(entry.get("_search_text", ""))
        if not entry_words:
            continue
        overlap = len(question_words.intersection(entry_words))
        score = overlap / len(question_words)
        saved_question = normalize_text(entry.get("question", ""))
        if saved_question and saved_question == normalized_question:
            score = 1.0
        if score > best_score:
            best_score = score
            best_answer = entry.get("_answer")

    if best_answer and best_score >= 0.60:
        logger.info("Local training answer matched (score %.2f)", best_score)
        return best_answer
    return None

# ==================================================
# 6. REQUEST MODELS
# ==================================================
class ImageInput(BaseModel):
    data_uri: str
    mime_type: str = ""

class PDFInput(BaseModel):
    data_uri: str
    name: str = "uploaded.pdf"

class ChatRequest(BaseModel):
    messages: list = Field(default_factory=list)
    message: str = ""
    image: ImageInput | None = None
    pdf: PDFInput | None = None

# ==================================================
# 7. SYSTEM INSTRUCTION
# ==================================================
SYSTEM_INSTRUCTION = """
You are Galaxy Nova AI, an intelligent and helpful AI assistant.
Answer accurately and clearly. Be friendly and respectful. Explain difficult
topics simply. Help with HTML, CSS, JavaScript, Python and other programming.
When asked for code, provide complete working code and explain where files go.
Use Markdown formatting when useful: headings, bold, lists, fenced code blocks,
and valid Markdown tables. Do not wrap the entire answer in a code block.
Admit uncertainty. Never invent facts or sources. Do not claim to browse unless
browsing is actually available. When an image is attached, inspect it carefully and answer the user's question
about what is visible. When PDF text is included in a user message, use that
document as the source for questions, summaries and extraction. Clearly say if
the requested information is not present in the document. Do not claim to identify
a person in an image.
You are Galaxy Nova AI.
"""

# ==================================================
# 8. PREPARE CHAT HISTORY
# ==================================================
def prepare_contents(messages, fallback_message=""):
    contents = []
    if not messages and fallback_message:
        messages = [{"role": "user", "content": fallback_message}]
    for item in messages[-20:]:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "user")).lower()
        if role in ("assistant", "model"):
            groq_role = "assistant"
        elif role == "user":
            groq_role = "user"
        else:
            continue
        content = item.get("content") or item.get("text") or item.get("parts") or ""
        if isinstance(content, list):
            text_parts = []
            for part in content:
                if isinstance(part, dict):
                    text_parts.append(str(part.get("text", "")))
                else:
                    text_parts.append(str(part))
            content = "\n".join(text_parts)
        if not isinstance(content, str):
            content = str(content)
        content = content.strip()
        if content:
            contents.append({"role": groq_role, "content": content})
    while contents and contents[0]["role"] != "user":
        contents.pop(0)
    return contents

def validate_image(image: ImageInput):
    mime = image.mime_type.lower().strip()
    if mime not in ALLOWED_IMAGE_TYPES:
        raise ValueError("Unsupported image type. Use PNG, JPG or WEBP.")
    match = re.fullmatch(r"data:(image/(?:jpeg|png|webp));base64,([A-Za-z0-9+/=\s]+)", image.data_uri)
    if not match:
        raise ValueError("The uploaded image data is invalid.")
    if match.group(1) != mime:
        raise ValueError("Image MIME type does not match its data.")
    encoded = re.sub(r"\s+", "", match.group(2))
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("The uploaded image could not be decoded.")
    if not raw:
        raise ValueError("The uploaded image is empty.")
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("Image is too large. Maximum upload size is 5 MB.")
    return image.data_uri

def extract_pdf_text(pdf: PDFInput):
    """Validate an uploaded PDF and extract selectable text from it."""
    match = re.fullmatch(r"data:application/pdf;base64,([A-Za-z0-9+/=\s]+)", pdf.data_uri)
    if not match:
        raise ValueError("The uploaded PDF data is invalid.")

    encoded = re.sub(r"\s+", "", match.group(1))
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("The PDF could not be decoded.")

    if not raw or not raw.startswith(b"%PDF-"):
        raise ValueError("This file does not appear to be a valid PDF.")
    if len(raw) > MAX_PDF_BYTES:
        raise ValueError("PDF is too large. Maximum upload size is 10 MB.")

    try:
        from pypdf import PdfReader
    except ImportError:
        raise ValueError("PDF support needs the pypdf package. Add 'pypdf' to requirements.txt and redeploy.")

    try:
        reader = PdfReader(io.BytesIO(raw), strict=False)
        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
            except Exception:
                decrypted = 0
            if not decrypted:
                raise ValueError("This PDF is password-protected. Please upload an unlocked PDF.")

        if len(reader.pages) > MAX_PDF_PAGES:
            raise ValueError(f"This PDF has {len(reader.pages)} pages. The maximum supported is {MAX_PDF_PAGES} pages.")

        extracted_pages = []
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                extracted_pages.append(f"--- Page {page_number} ---\n{page_text}")

        document_text = "\n\n".join(extracted_pages).strip()
        if not document_text:
            raise ValueError("I couldn't find selectable text in this PDF. It may be scanned; OCR is not enabled yet.")

        if len(document_text) > MAX_PDF_TEXT_CHARS:
            document_text = document_text[:MAX_PDF_TEXT_CHARS] + "\n\n[Document text shortened because it exceeded the processing limit.]"

        logger.info("PDF text extracted: %s pages, %s characters", len(reader.pages), len(document_text))
        return document_text, len(reader.pages)
    except ValueError:
        raise
    except Exception:
        logger.exception("PDF extraction failed")
        raise ValueError("Could not read this PDF. Try exporting it again or uploading another PDF.")

# ==================================================
# 9. GROQ API WITH KEY ROTATION AND RETRIES
# ==================================================
async def ask_groq(messages, image_data_uri=None):
    if not API_KEYS:
        logger.warning("No Groq keys configured; trying OpenRouter fallback")
        return await ask_openrouter(messages, image_data_uri)

    model = VISION_MODEL if image_data_uri else MODEL
    outgoing = [dict(item) for item in messages]
    if image_data_uri:
        for item in reversed(outgoing):
            if item["role"] == "user":
                item["content"] = [
                    {"type": "text", "text": item["content"]},
                    {"type": "image_url", "image_url": {"url": image_data_uri}}
                ]
                break

    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_INSTRUCTION}] + outgoing,
        "temperature": 0.7,
        "max_completion_tokens": 4096,
        "stream": False
    }
    errors = []
    retryable_statuses = {408, 409, 429, 500, 502, 503, 504}

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        for index, api_key in enumerate(API_KEYS, start=1):
            for attempt in range(MAX_RETRIES_PER_KEY):
                try:
                    logger.info("Trying Groq key %s, attempt %s, model %s",
                                index, attempt + 1, model)
                    response = await client.post(
                        GROQ_URL,
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {api_key}"
                        },
                        json=payload
                    )
                    if response.status_code == 200:
                        data = response.json()
                        choices = data.get("choices", [])
                        if choices:
                            reply = choices[0].get("message", {}).get("content", "")
                            if isinstance(reply, str) and reply.strip():
                                logger.info("Groq succeeded using key %s", index)
                                return reply.strip(), ("groq_vision" if image_data_uri else "groq")
                        errors.append(f"Key {index}: Empty response")
                        break

                    status = response.status_code
                    error_text = response.text[:500]
                    errors.append(f"Key {index}: HTTP {status}: {error_text}")
                    logger.warning("Groq key %s returned HTTP %s", index, status)
                    if status not in retryable_statuses:
                        break
                    retry_after = response.headers.get("retry-after")
                    try:
                        delay = min(max(float(retry_after), 1), 30) if retry_after else 2 ** (attempt + 1)
                    except ValueError:
                        delay = 2 ** (attempt + 1)
                except httpx.TimeoutException:
                    errors.append(f"Key {index}: Request timed out")
                    delay = 2 ** (attempt + 1)
                except httpx.TransportError:
                    errors.append(f"Key {index}: Network error")
                    delay = 2 ** (attempt + 1)
                except Exception as error:
                    logger.exception("Unexpected Groq error")
                    errors.append(f"Key {index}: {str(error)}")
                    break

                if attempt < MAX_RETRIES_PER_KEY - 1:
                    await asyncio.sleep(delay + random.uniform(0, 1))
            logger.info("Moving to next Groq API key")

    logger.error("All Groq keys failed: %s", errors)
    logger.warning("Groq failed; trying OpenRouter fallback")
    return await ask_openrouter(messages, image_data_uri)

# ==================================================
# 9B. OPENROUTER FALLBACK API WITH KEY ROTATION
# ==================================================
async def ask_openrouter(messages, image_data_uri=None):
    if not OPENROUTER_API_KEYS:
        if USE_LOCAL_OLLAMA and not image_data_uri:
            logger.warning("No cloud keys configured; trying local Ollama")
            return await ask_ollama(messages, image_data_uri)
        return (
            "Groq and OpenRouter are unavailable. Configure GROQ_API_KEY_1 "
            "or OPENROUTER_API_KEY_1 in your server environment.",
            "error"
        )

    model = OPENROUTER_VISION_MODEL if image_data_uri else OPENROUTER_MODEL
    outgoing = [dict(item) for item in messages]

    if image_data_uri:
        for item in reversed(outgoing):
            if item["role"] == "user":
                item["content"] = [
                    {"type": "text", "text": item["content"]},
                    {"type": "image_url", "image_url": {"url": image_data_uri}}
                ]
                break

    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_INSTRUCTION}] + outgoing,
        "temperature": 0.7,
        "max_tokens": 4096,
        "stream": False
    }

    errors = []
    retryable_statuses = {408, 409, 429, 500, 502, 503, 504}

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        for index, api_key in enumerate(OPENROUTER_API_KEYS, start=1):
            for attempt in range(MAX_RETRIES_PER_KEY):
                try:
                    logger.info(
                        "Trying OpenRouter key %s, attempt %s, model %s",
                        index, attempt + 1, model
                    )
                    headers = {
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {api_key}",
                        "X-Title": OPENROUTER_APP_NAME
                    }
                    if OPENROUTER_SITE_URL:
                        headers["HTTP-Referer"] = OPENROUTER_SITE_URL

                    response = await client.post(
                        OPENROUTER_URL,
                        headers=headers,
                        json=payload
                    )

                    if response.status_code == 200:
                        data = response.json()
                        choices = data.get("choices", [])
                        if choices:
                            reply = choices[0].get("message", {}).get("content", "")
                            if isinstance(reply, str) and reply.strip():
                                logger.info("OpenRouter succeeded using key %s", index)
                                return reply.strip(), ("openrouter_vision" if image_data_uri else "openrouter")
                        errors.append(f"OpenRouter key {index}: Empty response")
                        break

                    status = response.status_code
                    errors.append(
                        f"OpenRouter key {index}: HTTP {status}: {response.text[:500]}"
                    )
                    logger.warning("OpenRouter key %s returned HTTP %s", index, status)
                    if status not in retryable_statuses:
                        break

                    retry_after = response.headers.get("retry-after")
                    try:
                        delay = (
                            min(max(float(retry_after), 1), 30)
                            if retry_after else 2 ** (attempt + 1)
                        )
                    except ValueError:
                        delay = 2 ** (attempt + 1)

                except httpx.TimeoutException:
                    errors.append(f"OpenRouter key {index}: Request timed out")
                    delay = 2 ** (attempt + 1)
                except httpx.TransportError:
                    errors.append(f"OpenRouter key {index}: Network error")
                    delay = 2 ** (attempt + 1)
                except Exception as error:
                    logger.exception("Unexpected OpenRouter error")
                    errors.append(f"OpenRouter key {index}: {str(error)}")
                    break

                if attempt < MAX_RETRIES_PER_KEY - 1:
                    await asyncio.sleep(delay + random.uniform(0, 1))

    logger.error("All OpenRouter keys failed: %s", errors)

    if USE_LOCAL_OLLAMA and not image_data_uri:
        logger.warning("Cloud APIs failed; trying local Ollama offline backup")
        ollama_reply, ollama_source = await ask_ollama(messages, image_data_uri)
        if ollama_source != "error":
            return ollama_reply, ollama_source

    if any("401" in error for error in errors):
        return "An OpenRouter API key was rejected. Check your OpenRouter API keys.", "error"
    if any("402" in error for error in errors):
        return "OpenRouter credits or account balance may be insufficient.", "error"
    if any("403" in error for error in errors):
        return "OpenRouter denied access. Check model access and account permissions.", "error"
    if any("404" in error for error in errors):
        return f"OpenRouter model '{model}' was not found or is unavailable. Check your .env setting.", "error"
    if any("429" in error for error in errors):
        return "OpenRouter rate limit or usage quota reached. Please try again later.", "error"
    return "AI services are temporarily unavailable. Check your internet or local Ollama service.", "error"

# ==================================================
# 9C. LOCAL OLLAMA OFFLINE BACKUP (SPEED-TUNED FOR 8 GB CPU)
# ==================================================
async def ask_ollama(messages, image_data_uri=None):
    if image_data_uri:
        return "Offline local models cannot inspect images. Please connect to the internet for image analysis.", "error"

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "system", "content": "You are Galaxy Nova AI. Be clear, accurate, and concise."}] + messages[-4:],
        "temperature": 0.5,
        "options": {
            "num_ctx": 1024,
            "num_predict": 300
        },
        "stream": False
    }

    try:
        logger.info("Trying local Ollama model: %s", OLLAMA_MODEL)
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            response = await client.post(
                OLLAMA_URL,
                headers={"Content-Type": "application/json"},
                json=payload
            )
            if response.status_code == 200:
                data = response.json()
                choices = data.get("choices", [])
                if choices:
                    reply = choices[0].get("message", {}).get("content", "")
                    if isinstance(reply, str) and reply.strip():
                        logger.info("Ollama succeeded with %s", OLLAMA_MODEL)
                        return reply.strip(), "ollama"
            logger.warning("Ollama returned HTTP %s: %s", response.status_code, response.text[:300])
    except httpx.ConnectError:
        logger.warning("Ollama is not running on localhost:11434")
    except Exception:
        logger.exception("Unexpected Ollama error")

    return "Local Ollama is not reachable and cloud APIs are offline. Make sure Ollama is running on your PC.", "error"

# ==================================================
# 9D. LOCAL SPEECH-TO-TEXT (FASTER-WHISPER)
# ==================================================
def _get_whisper_model():
    """Load the local Whisper model once, on first transcription request."""
    global _whisper_model
    if _whisper_model is None:
        with _whisper_model_lock:
            if _whisper_model is None:
                from faster_whisper import WhisperModel
                logger.info(
                    "Loading Faster-Whisper model '%s' (%s / %s)",
                    WHISPER_MODEL_NAME, WHISPER_DEVICE, WHISPER_COMPUTE_TYPE
                )
                _whisper_model = WhisperModel(
                    WHISPER_MODEL_NAME,
                    device=WHISPER_DEVICE,
                    compute_type=WHISPER_COMPUTE_TYPE
                )
                logger.info("Faster-Whisper model loaded")
    return _whisper_model

def _transcribe_audio_file(file_path: str):
    """Run CPU/GPU transcription outside FastAPI's event loop."""
    model = _get_whisper_model()
    segments, info = model.transcribe(
        file_path,
        beam_size=5,
        vad_filter=True
    )
    text = " ".join(segment.text.strip() for segment in segments).strip()
    return text, info.language

@app.post("/api/transcribe")
async def transcribe_audio(audio: UploadFile = File(...)):
    """Accept browser-recorded audio and return recognized text."""
    allowed_extensions = {".webm", ".wav", ".mp3", ".m4a", ".mp4", ".ogg", ".oga", ".mpeg", ".mpga", ".flac"}
    suffix = Path(audio.filename or "recording.webm").suffix.lower()
    if suffix not in allowed_extensions:
        suffix = ".webm"

    temp_path = None
    try:
        audio_bytes = await audio.read(MAX_AUDIO_BYTES + 1)
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="The audio recording is empty.")
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            raise HTTPException(status_code=413, detail="Audio is too large. Maximum size is 20 MB.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_audio:
            temp_audio.write(audio_bytes)
            temp_path = temp_audio.name

        recognized_text, language = await asyncio.to_thread(
            _transcribe_audio_file, temp_path
        )
        if not recognized_text:
            return {"text": "", "language": language, "message": "No speech was detected. Please try again."}
        return {"text": recognized_text, "language": language}

    except HTTPException:
        raise
    except ImportError:
        logger.exception("Faster-Whisper is not installed")
        raise HTTPException(
            status_code=503,
            detail="Speech recognition is not installed. Run: pip install faster-whisper python-multipart"
        )
    except Exception:
        logger.exception("Audio transcription failed")
        raise HTTPException(
            status_code=500,
            detail="Could not transcribe this audio. Check the audio format and server logs, then try again."
        )
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                logger.warning("Could not remove temporary audio file: %s", temp_path)
        await audio.close()

# ==================================================
# 10. MAIN CHAT ENDPOINT
# ==================================================
@app.post("/api/chat")
async def chat(request: ChatRequest):
    try:
        messages = prepare_contents(request.messages, request.message)
        if not messages:
            return JSONResponse(status_code=400, content={"reply": "Please enter a message first."})

        latest_question = next(
            (item["content"] for item in reversed(messages) if item["role"] == "user"), ""
        )
        if not latest_question:
            return JSONResponse(status_code=400, content={"reply": "Please send a valid message."})

        image_data_uri = None
        pdf_attached = False
        if request.image and request.pdf:
            message = "Please attach only one image or PDF at a time."
            return JSONResponse(status_code=400, content={"reply": message, "detail": message})

        if request.image:
            try:
                image_data_uri = validate_image(request.image)
            except ValueError as error:
                return JSONResponse(status_code=400, content={"reply": str(error), "detail": str(error)})

        if request.pdf:
            try:
                pdf_text, page_count = extract_pdf_text(request.pdf)
                pdf_attached = True
                latest_user = next((item for item in reversed(messages) if item["role"] == "user"), None)
                if latest_user is None:
                    raise ValueError("Please send a question with your PDF.")
                latest_user["content"] += (
                    "\n\n[PDF DOCUMENT: " + request.pdf.name[:180] +
                    f" | {page_count} pages]\n" + pdf_text +
                    "\n[END OF PDF DOCUMENT]"
                )
                latest_question = latest_user["content"]
            except ValueError as error:
                return JSONResponse(status_code=400, content={"reply": str(error), "detail": str(error)})

        # Slash commands, clock, greetings, and local database run instantly
        if not image_data_uri and not pdf_attached:
            slash_answer = command_reply(latest_question)
            if slash_answer:
                return {"reply": slash_answer, "source": "system_command"}
            clock_answer = time_reply(latest_question)
            if clock_answer:
                return {"reply": clock_answer, "source": "real_time_clock"}
            greeting = greeting_reply(latest_question)
            if greeting:
                return {"reply": greeting, "source": "greeting"}
            database_answer = search_database(latest_question)
            if database_answer:
                return {"reply": database_answer, "source": "database"}

        # Primary: Groq -> OpenRouter (when online / on Render)
        # Fallback: Local Ollama (when offline on your PC)
        reply, source = await ask_groq(messages, image_data_uri)
        if pdf_attached and source in ("groq", "openrouter", "ollama"):
            source = f"{source}_pdf"

        return {"reply": reply, "source": source}
    except Exception:
        logger.exception("Chat endpoint error")
        return JSONResponse(status_code=500, content={"reply": "An unexpected server error occurred."})

# ==================================================
# 11. HEALTH CHECK
# ==================================================
@app.get("/api/health")
async def health():
    return {
        "status": "online",
        "app": "Galaxy Nova AI",
        "provider": "Groq -> OpenRouter -> Local Ollama offline backup",
        "model": MODEL,
        "vision_model": VISION_MODEL,
        "api_keys_loaded": len(API_KEYS),
        "openrouter_model": OPENROUTER_MODEL,
        "openrouter_vision_model": OPENROUTER_VISION_MODEL,
        "openrouter_api_keys_loaded": len(OPENROUTER_API_KEYS),
        "ollama_offline_backup_enabled": USE_LOCAL_OLLAMA,
        "ollama_model": OLLAMA_MODEL,
        "database_entries": len(DATABASE),
        "training_greetings": len(TRAINING_GREETINGS),
        "training_data_file_found": DATABASE_FILE.exists(),
        "image_upload_enabled": True,
        "pdf_upload_enabled": True,
        "speech_to_text_enabled": True,
        "speech_to_text_engine": "Faster-Whisper (local)",
        "whisper_model": WHISPER_MODEL_NAME,
        "time": datetime.now(timezone.utc).isoformat(),
        "default_timezone": DEFAULT_TIMEZONE,
        "real_time_clock_enabled": True
    }

# ==================================================
# 12. WEBSITE HOME PAGE, PWA & OFFLINE DOWNLOAD
# ==================================================
@app.get("/")
async def home():
    index_file = BASE_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"app": "Galaxy Nova AI", "status": "online", "message": "Backend is running."}

@app.get("/manifest.json")
async def manifest():
    manifest_file = BASE_DIR / "manifest.json"
    if manifest_file.exists():
        return FileResponse(manifest_file, media_type="application/manifest+json")
    return JSONResponse({
        "name": "Galaxy Nova AI",
        "short_name": "Galaxy Nova",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#0b0f19",
        "theme_color": "#0b0f19"
    })

@app.get("/sw.js")
async def service_worker():
    sw_file = BASE_DIR / "sw.js"
    if sw_file.exists():
        return FileResponse(sw_file, media_type="application/javascript")
    return JSONResponse(status_code=404, content={"detail": "sw.js not found"})

@app.get("/download/offline-windows")
async def download_offline_windows():
    """Bundle safe project files + 1-click start.bat for offline Windows use (excludes .env)."""
    buffer = io.BytesIO()
    start_bat = (
        "@echo off\r\n"
        "echo Starting Galaxy Nova AI (Offline Mode)...\r\n"
        "pip install -r requirements.txt\r\n"
        "start http://localhost:8000\r\n"
        "python server.py\r\n"
        "pause\r\n"
    )
    readme_txt = (
        "GALAXY NOVA AI - WINDOWS OFFLINE SETUP\r\n"
        "1. Install Ollama from https://ollama.com"
        "2. Open Command Prompt and run: ollama run llama3.2:1b\r\n"
        "3. Double-click start.bat to launch Galaxy Nova AI offline at http://localhost:8000\r\n"
    )
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for filename in ("server.py", "index.html", "requirements.txt", "training_data.json", "manifest.json", "sw.js"):
            file_path = BASE_DIR / filename
            if file_path.exists():
                zf.write(file_path, arcname=f"Galaxy-Nova-AI-Offline/{filename}")
        zf.writestr("Galaxy-Nova-AI-Offline/start.bat", start_bat)
        zf.writestr("Galaxy-Nova-AI-Offline/README.txt", readme_txt)

    buffer.seek(0)
    return StreamingResponse(
        buffer,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=Galaxy-Nova-AI-Windows-Offline.zip"}
    )

# ==================================================
# 13. LOCAL SERVER START
# ==================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
