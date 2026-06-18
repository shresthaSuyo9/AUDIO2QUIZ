from fastapi import FastAPI, File, UploadFile, HTTPException, Request, Depends, status, Form
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy import create_engine, Column, Integer, String, DateTime, Text, Boolean, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
try:
    from faster_whisper import WhisperModel
    HAS_FASTER_WHISPER = True
except ImportError:
    HAS_FASTER_WHISPER = False
import whisper  # kept for raw WAV fallback path
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import tempfile
import asyncio
import numpy as np
from pathlib import Path
import io
from datetime import datetime, timedelta
import wave
import jwt
from jwt.exceptions import PyJWTError, ExpiredSignatureError
import bcrypt
import hashlib
import secrets
import json
import re
from typing import List, Dict, Optional
import random
from pydantic import BaseModel
import anthropic
from huggingface_hub import InferenceClient
from huggingface_hub.errors import HfHubHTTPError

app = FastAPI(title="Audio Transcription Service")

# Serve static assets (logo, etc.) from /static
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


# ==================== Local secrets loader ====================
# Reads KEY=VALUE lines from a gitignored `.env.secret` file into the environment
# at startup, so HF_TOKEN / ANTHROPIC_API_KEY are picked up automatically without
# having to set OS environment variables every session. Env vars already set in
# the shell always take precedence over the file.
def _load_local_env(path: str = ".env.secret") -> None:
    try:
        if not os.path.exists(path):
            return
        loaded = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
                    loaded.append(key)
        if loaded:
            print(f"✓ Loaded local secrets from {path}: {', '.join(loaded)}")
    except Exception as e:
        print(f"Could not load {path}: {e}")


_load_local_env()


# ==================== Claude API Client ====================
# Set ANTHROPIC_API_KEY in your environment before running.
# e.g.  setx ANTHROPIC_API_KEY "sk-ant-..."
claude_client = anthropic.Anthropic(
    api_key=os.environ.get("ANTHROPIC_API_KEY", "")
)
CLAUDE_MODEL = "claude-sonnet-4-5"

# ==================== Hugging Face Inference Client ====================
# Set HF_TOKEN in your environment before running.
# e.g.  setx HF_TOKEN "hf_..."
HF_TOKEN              = os.environ.get("HF_TOKEN", "")
HF_SUMMARY_MODEL      = os.environ.get("HF_SUMMARY_MODEL", "facebook/bart-large-cnn")
# Qwen2.5-7B routes to a FAST provider on most HF tiers (~2s vs ~25s for Llama-3.1-8B).
# Used for both quiz and chat. Override via HF_CHAT_MODEL if your tier differs.
HF_CHAT_MODEL         = os.environ.get("HF_CHAT_MODEL",    "Qwen/Qwen2.5-7B-Instruct")

# ---- Summary model chain (FAST → fallback) ----
# Ordered for SPEED first: Qwen2.5-7B is consistently the fastest serviceable model
# on the HF Inference router. Bigger models follow only if the fast one is down.
# Walked top-first; first usable response wins and is cached. Override with:
#   HF_SUMMARY_CHAT_MODEL   — a single model name (overrides the chain)
#   HF_SUMMARY_CHAT_MODELS  — comma-separated chain in priority order
_DEFAULT_SUMMARY_MODEL_CHAIN = (
    "Qwen/Qwen2.5-7B-Instruct,"              # FAST (~2s) — primary for speed
    "Qwen/Qwen2.5-72B-Instruct,"             # higher quality, still reasonable
    "meta-llama/Llama-3.1-8B-Instruct,"      # fallback
    "meta-llama/Llama-3.3-70B-Instruct"      # last resort (slower)
)
HF_SUMMARY_CHAT_MODELS = [
    m.strip() for m in os.environ.get(
        "HF_SUMMARY_CHAT_MODELS",
        os.environ.get("HF_SUMMARY_CHAT_MODEL", _DEFAULT_SUMMARY_MODEL_CHAIN),
    ).split(",")
    if m.strip()
]
# Cache of the first model in the chain that's actually working on the user's
# HF tier — avoids re-trying unavailable top-tier models on every summary call.
_HF_SUMMARY_MODEL_CACHE: Optional[str] = None

hf_client: Optional[InferenceClient] = InferenceClient(token=HF_TOKEN) if HF_TOKEN else None


def _hf_summarize(text: str, max_length: int = 160, min_length: int = 50) -> Optional[str]:
    """
    Summarize via Hugging Face's BART-CNN model. Returns None on any failure
    so the caller can fall back to another tier.
    """
    if not hf_client:
        return None
    try:
        snippet = text[:3500]
        result = hf_client.summarization(
            snippet,
            model=HF_SUMMARY_MODEL,
            parameters={"max_length": max_length, "min_length": min_length, "do_sample": False},
        )
        # huggingface_hub returns a SummarizationOutput dataclass with .summary_text
        out = getattr(result, "summary_text", None)
        if not out and isinstance(result, dict):
            out = result.get("summary_text")
        if not out and isinstance(result, list) and result:
            first = result[0]
            out = getattr(first, "summary_text", None) or (first.get("summary_text") if isinstance(first, dict) else None)
        return out.strip() if out else None
    except HfHubHTTPError as e:
        print(f"HF summary HTTP error: {e}")
    except Exception as e:
        print(f"HF summary error: {e}")
    return None


def _hf_chat(system: str, user: str, history: Optional[list] = None,
             max_tokens: int = 600, temperature: float = 0.4,
             model: Optional[str] = None) -> Optional[str]:
    """
    Chat completion via Hugging Face Inference API (OpenAI-compatible).
    `model` defaults to HF_CHAT_MODEL but can be overridden per-call (e.g. the
    summarizer uses HF_SUMMARY_CHAT_MODEL — a larger reasoning model).
    Returns the assistant's text or None on failure.
    """
    if not hf_client:
        return None
    chosen_model = model or HF_CHAT_MODEL
    try:
        msgs: list = [{"role": "system", "content": system}]
        if history:
            for turn in history:
                role    = turn.get("role")
                content = (turn.get("content") or "").strip()
                if role in ("user", "assistant") and content:
                    msgs.append({"role": role, "content": content})
        msgs.append({"role": "user", "content": user})

        result = hf_client.chat_completion(
            messages=msgs,
            model=chosen_model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        choices = getattr(result, "choices", None) or (result.get("choices") if isinstance(result, dict) else None)
        if choices:
            first = choices[0]
            msg   = getattr(first, "message", None) or (first.get("message") if isinstance(first, dict) else None)
            if msg is not None:
                content = getattr(msg, "content", None) or (msg.get("content") if isinstance(msg, dict) else None)
                if content:
                    return content.strip()
    except HfHubHTTPError as e:
        print(f"HF chat HTTP error ({chosen_model}): {e}")
    except Exception as e:
        print(f"HF chat error ({chosen_model}): {e}")
    return None

# Security configurations
SECRET_KEY = secrets.token_urlsafe(32)
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

security = HTTPBearer(auto_error=False)

# ==================== PostgreSQL Database Configuration ====================
DB_USER     = os.environ.get("DB_USER",     "postgres")
DB_PASSWORD = os.environ.get("DB_PASSWORD", "12345")
DB_HOST     = os.environ.get("DB_HOST",     "localhost")
DB_PORT     = os.environ.get("DB_PORT",     "5432")
DB_NAME     = os.environ.get("DB_NAME",     "audio")

DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

DATABASE_CONFIG = {
    'ENGINE':   'postgresql',
    'NAME':     DB_NAME,
    'USER':     DB_USER,
    'PASSWORD': DB_PASSWORD,
    'HOST':     DB_HOST,
    'PORT':     DB_PORT,
}

SQLALCHEMY_DATABASE_URL = DATABASE_URL
engine       = create_engine(SQLALCHEMY_DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base         = declarative_base()

# ==================== Database Models ====================
class User(Base):
    """User model for authentication"""
    __tablename__ = "users"

    id              = Column(Integer, primary_key=True, index=True, autoincrement=True)
    username        = Column(String(50),  unique=True, index=True, nullable=False)
    email           = Column(String(100), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    is_active       = Column(Boolean,  default=True)
    created_at      = Column(DateTime, default=datetime.utcnow)
    updated_at      = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class Transcription(Base):
    """Transcription model for storing audio transcriptions"""
    __tablename__ = "transcriptions"

    id                 = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id            = Column(Integer, index=True, nullable=False)
    username           = Column(String(50), index=True, nullable=False)
    filename           = Column(String(255), nullable=False)
    transcription_text = Column(Text, nullable=False)
    summary            = Column(Text, nullable=True)
    quiz_json          = Column(Text, nullable=True)
    language           = Column(String(20), nullable=True)
    duration           = Column(Integer, nullable=True)
    created_at         = Column(DateTime, default=datetime.utcnow)


def _run_migrations():
    """Run any pending DB column migrations safely."""
    with engine.connect() as conn:
        for col, col_type in [("quiz_json", "TEXT"), ("summary", "TEXT")]:
            try:
                conn.execute(text(f"ALTER TABLE transcriptions ADD COLUMN {col} {col_type};"))
                conn.commit()
                print(f"✓ Column '{col}' added successfully!")
            except Exception as e:
                if "already exists" in str(e):
                    print(f"✓ Column '{col}' already exists")
                else:
                    print(f"Migration note ({col}): {e}")


print("Creating database tables...")
Base.metadata.create_all(bind=engine)
_run_migrations()
print("✓ Database tables ready!")

templates = Jinja2Templates(directory="templates")

# ==================== Whisper (faster-whisper preferred) ====================
WHISPER_MODEL_SIZE  = os.environ.get("WHISPER_MODEL", "tiny")
WHISPER_CPU_THREADS = int(os.environ.get("WHISPER_CPU_THREADS", "2"))
WHISPER_MAX_PARALLEL = int(os.environ.get("WHISPER_MAX_PARALLEL", "4"))
WHISPER_CHUNK_SECONDS = int(os.environ.get("WHISPER_CHUNK_SECONDS", "60"))

if HAS_FASTER_WHISPER:
    print(f"Loading faster-whisper '{WHISPER_MODEL_SIZE}' (int8, {WHISPER_CPU_THREADS} threads/inference)...")
    fw_model = WhisperModel(
        WHISPER_MODEL_SIZE,
        device="cpu",
        compute_type="int8",
        cpu_threads=WHISPER_CPU_THREADS,
        num_workers=1,
    )
    whisper_model = None
    print(f"✓ faster-whisper '{WHISPER_MODEL_SIZE}' loaded — chunked parallel transcription ENABLED")
    print(f"  ↳ {WHISPER_MAX_PARALLEL} parallel chunks × {WHISPER_CHUNK_SECONDS}s on a {os.cpu_count()}-core CPU")
else:
    print(f"faster-whisper not available — falling back to openai-whisper '{WHISPER_MODEL_SIZE}'")
    fw_model = None
    whisper_model = whisper.load_model(WHISPER_MODEL_SIZE)
    print(f"✓ openai-whisper '{WHISPER_MODEL_SIZE}' loaded (slower; install faster-whisper for 4x speedup)")

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


# ==================== Database Dependency ====================
def get_db():
    """Database session dependency"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ==================== Auth Helper Functions ====================
def hash_password(password: str) -> str:
    """Hash password using SHA256 + bcrypt"""
    sha256_hash = hashlib.sha256(password.encode('utf-8')).hexdigest()
    salt   = bcrypt.gensalt()
    hashed = bcrypt.hashpw(sha256_hash.encode('utf-8'), salt)
    return hashed.decode('utf-8')


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify password using SHA256 + bcrypt"""
    sha256_hash = hashlib.sha256(plain_password.encode('utf-8')).hexdigest()
    return bcrypt.checkpw(sha256_hash.encode('utf-8'), hashed_password.encode('utf-8'))


def create_access_token(data: dict):
    """Create JWT access token"""
    to_encode = data.copy()
    expire    = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def verify_token(token: str):
    """Verify JWT token and return username"""
    try:
        payload  = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        return username
    except (ExpiredSignatureError, PyJWTError):
        return None


async def get_current_user(request: Request, db: Session = Depends(get_db)):
    """Get current authenticated user from cookie"""
    token = request.cookies.get("access_token")
    if not token:
        return None
    username = verify_token(token)
    if not username:
        return None
    return db.query(User).filter(User.username == username, User.is_active == True).first()


# ==================== Tiered Summary (Claude → HF → extractive) ====================
LONG_TEXT_THRESHOLD = int(os.environ.get("LONG_TEXT_THRESHOLD", "12000"))

# ---- Adaptive summary length ----
# The summary length scales with how long the recording is, so a 2-3 minute clip
# gets a tight ~8-line summary while longer recordings get proportionally more.
# Rate is ~3 lines per spoken minute (≈150 words/min), clamped to [MIN, MAX].
WORDS_PER_MINUTE        = float(os.environ.get("SUMMARY_WORDS_PER_MIN", "150"))
SUMMARY_LINES_PER_MIN   = float(os.environ.get("SUMMARY_LINES_PER_MIN", "3"))
SUMMARY_MIN_LINES       = int(os.environ.get("SUMMARY_MIN_LINES", "5"))
SUMMARY_MAX_LINES       = int(os.environ.get("SUMMARY_MAX_LINES", "20"))


def _summary_target_lines(text: str) -> int:
    """
    Pick a target summary length (in lines/sentences) from the transcript size.
    Speaking rate ≈ WORDS_PER_MINUTE, so a 2-3 min clip (~300-450 words) lands on
    ~8 lines; longer recordings scale up to SUMMARY_MAX_LINES.
    """
    words   = len((text or "").split())
    minutes = words / WORDS_PER_MINUTE if WORDS_PER_MINUTE else 0
    target  = round(minutes * SUMMARY_LINES_PER_MIN)
    return max(SUMMARY_MIN_LINES, min(SUMMARY_MAX_LINES, target))


def _split_text_into_chunks(text: str, chunk_chars: int = 4000) -> List[str]:
    """Split text into chunks at sentence boundaries, ≤ chunk_chars each."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks: List[str] = []
    cur = ""
    for s in sentences:
        if len(cur) + len(s) + 1 <= chunk_chars:
            cur = (cur + " " + s).strip() if cur else s
        else:
            if cur:
                chunks.append(cur)
            cur = s if len(s) <= chunk_chars else s[:chunk_chars]
    if cur:
        chunks.append(cur)
    return chunks or [text]


def build_comprehensive_summary_system(target_lines: int) -> str:
    """
    Build the analytical-summary system prompt for a specific target length.
    `target_lines` ≈ number of sentences/lines the summary should run (derived
    from the recording length by `_summary_target_lines`).
    """
    # Group the lines into a sensible number of short paragraphs.
    paragraphs = max(1, min(4, round(target_lines / 4)))
    return (
        "You are an expert analyst and educator. You will be given the transcript of "
        "an audio recording. Your job is NOT to paraphrase — it is to ANALYZE the "
        "content and produce a knowledgeable, insightful summary that helps the reader "
        "deeply understand the material.\n\n"

        f"TARGET LENGTH: approximately {target_lines} sentences (about {target_lines} "
        f"lines), grouped into {paragraphs} short paragraph(s). Scale the depth to this "
        "length — do not pad to reach it, and do not drop important content to stay "
        "under it. This length is matched to how long the recording is.\n\n"

        "Your summary should:\n\n"

        "1. OPEN by identifying the subject and the speaker's overall purpose, intent, "
        "or thesis in one substantive sentence.\n\n"

        "2. EXPLAIN the key concepts, arguments, and ideas — do not merely list them. "
        "When the transcript introduces a term or concept that benefits from a brief "
        "definition or background context, give that context in your own words so the "
        "summary stands on its own. Use general knowledge to clarify, but DO NOT "
        "contradict the speaker and DO NOT invent specific facts, names, numbers, or quotes.\n\n"

        "3. CAPTURE the important details, facts, names, numbers, and examples the "
        "speaker actually mentions. Prioritise the most important ones if space is tight.\n\n"

        "4. CLOSE with the speaker's most important takeaways or conclusions — what the "
        "listener should walk away understanding.\n\n"

        "STYLE:\n"
        "- Plain flowing prose. Separate paragraphs by exactly one blank line.\n"
        "- Clear, intelligent, accessible language. Define jargon briefly when first used.\n"
        "- No markdown headers (#, ##), no bullet points (-, *), no numbered lists.\n"
        "- No meta-preamble. NEVER begin with phrases like \"Here is a summary\", "
        "\"This transcript discusses\", \"In this audio\", \"The speaker talks about\", "
        "or any similar wrapper. Start directly with substantive content.\n"
        "- Do not end mid-thought or mid-sentence.\n\n"

        "ACCURACY RULES:\n"
        "- Every specific claim attributed to the speaker MUST come from the transcript.\n"
        "- Light contextual definitions of widely-known concepts are allowed and welcomed.\n"
        "- Never invent specific facts, names, numbers, citations, or quotes.\n\n"

        "Output ONLY the summary text, starting with the first sentence. Nothing before "
        "it, nothing after it."
    )

# Per-chunk (map step) prompt — shorter, focused on extracting the points of THAT chunk only
CHUNK_SUMMARY_SYSTEM = (
    "You are a careful note-taker. Summarize the following passage from a longer "
    "audio transcript. Capture every distinct point, fact, name, number, and example "
    "that appears in this passage — but ONLY what is actually in this passage. "
    "Output 4 to 8 sentences in plain prose. No headers, no bullets, no preface like "
    "\"This passage discusses\". Start directly with the first sentence of the summary."
)


def _clean_summary_output(text: str) -> str:
    """
    Strip *only* clear meta-preamble patterns and stray markdown the prompt forbade.
    Kept conservative on purpose: false positives here destroy real content.
    A pattern is only stripped when it's plainly a meta-line (ends with `:` then
    newline, or is a markdown header on its own line).
    """
    if not text:
        return ""
    out = text.strip()

    # Strip wrapping ``` fences if present
    out = re.sub(r'^```(?:\w+)?\s*\n', '', out)
    out = re.sub(r'\n\s*```\s*$', '', out).strip()

    # Loop a couple of times to peel stacked prefaces ("Summary:\n## Topic\n...")
    preface_patterns = [
        # "Here's a summary:" / "Here is a comprehensive summary of the audio:"
        # — must END with a colon and a line break (so it's clearly a meta-line)
        r"^here(?:'s| is)?\s+(?:a\s+)?(?:\w+\s+){0,4}summary(?:[^:\n]{0,80})?:\s*\n+",
        # "Summary:" / "Summary -" alone on a line
        r"^summary\s*[:\-–]\s*\n+",
        # Bare "Summary" as a header line
        r"^summary\s*\n+",
        # Markdown headers at the very start (#, ##, ###, ...)
        r"^#{1,6}\s+[^\n]+\n+",
        # Bold/italic-only header line followed by a blank line
        r"^\*{1,3}[^*\n]+\*{1,3}\s*\n\n+",
    ]
    for _ in range(3):
        before = out
        for p in preface_patterns:
            out = re.sub(p, "", out, count=1, flags=re.IGNORECASE).strip()
        if out == before:
            break

    # Drop stray bullet markers at the start of any paragraph (prompt said no bullets)
    out = re.sub(r'^[•\-\*]\s+', '', out, flags=re.MULTILINE)
    # Collapse 3+ consecutive newlines into a paragraph break
    out = re.sub(r'\n{3,}', '\n\n', out).strip()
    return out


def _claude_summarize(text: str, system_prompt: str, max_tokens: int) -> Optional[str]:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        msg = claude_client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": f"Transcript to summarize:\n\n{text}"}],
        )
        out = msg.content[0].text.strip()
        return _clean_summary_output(out) or None
    except Exception as e:
        print(f"  Claude summary error: {e}")
        return None


def _try_summary_model(model: str, system_prompt: str, user_msg: str,
                       max_tokens: int, min_chars: int = 200) -> Optional[str]:
    """Single attempt against one model. Returns cleaned text or None."""
    out = _hf_chat(system_prompt, user_msg, max_tokens=max_tokens,
                   temperature=0.3, model=model)
    if not out:
        return None
    cleaned = _clean_summary_output(out)
    if cleaned and len(cleaned) >= min_chars:
        return cleaned
    return None


def _hf_chat_summarize(text: str, system_prompt: str, max_tokens: int = 550,
                       min_chars: int = 200) -> Optional[str]:
    """
    Summarize via the best HF chat model that's actually serviceable on the
    user's HF tier. Walks HF_SUMMARY_CHAT_MODELS top-first; the first model
    that returns a usable analytical summary wins and is cached for subsequent
    calls (so we don't pay the cold-call on unavailable top-tier models every
    time).
    """
    global _HF_SUMMARY_MODEL_CACHE
    if not hf_client or not HF_SUMMARY_CHAT_MODELS:
        return None

    user_msg = f"Audio transcript to analyze and summarize:\n\n{text[:12000]}"

    # Fast path: try the previously-known working model first
    if _HF_SUMMARY_MODEL_CACHE:
        cleaned = _try_summary_model(_HF_SUMMARY_MODEL_CACHE, system_prompt, user_msg, max_tokens, min_chars)
        if cleaned:
            print(f"  ✓ analytical summary via {_HF_SUMMARY_MODEL_CACHE}")
            return cleaned
        # Cached model failed — invalidate so we walk the chain again
        print(f"  ⚠ cached summary model failed ({_HF_SUMMARY_MODEL_CACHE}); re-walking chain")
        _HF_SUMMARY_MODEL_CACHE = None

    # Walk the chain best → fallback
    for model in HF_SUMMARY_CHAT_MODELS:
        cleaned = _try_summary_model(model, system_prompt, user_msg, max_tokens, min_chars)
        if cleaned:
            _HF_SUMMARY_MODEL_CACHE = model
            print(f"  ✓ analytical summary via {model} (chain position {HF_SUMMARY_CHAT_MODELS.index(model) + 1}/{len(HF_SUMMARY_CHAT_MODELS)})")
            return cleaned

    return None


def _summary_one_pass(text: str, *, comprehensive: bool, target_lines: int = 8) -> str:
    """
    Run a single summarization pass through the tiers.
    `comprehensive=True`  → analytical summary ≈ `target_lines` lines (final summary).
    `comprehensive=False` → 4-8 sentence chunk summary (map step).

    Tier order for the comprehensive pass is Claude → HF chat → BART → extractive.
    Claude is first because it is both fast (~3-5s) and high quality, which keeps the
    whole pipeline under the 15s budget instead of walking the slow HF model chain.
    """
    if comprehensive:
        system_prompt = build_comprehensive_summary_system(target_lines)
        # ~35 tokens/line + headroom, bounded so we never wait on a runaway response.
        max_tokens = min(900, int(target_lines * 35) + 150)
        # Floor for "is this a real summary": scales with target so a short clip's
        # 5-line summary isn't rejected for being under a fixed 200-char bar.
        min_chars  = max(120, target_lines * 20)

        # Tier 1: Claude — fast + reliable + high quality (primary per config).
        out = _claude_summarize(text[:14000], system_prompt, max_tokens=max_tokens)
        if out and len(out) >= min_chars:
            print(f"  ✓ analytical summary via Claude (~{target_lines} lines, {len(out)} chars)")
            return out
        # Tier 2: HF analytical chat model (free fallback).
        out = _hf_chat_summarize(text, system_prompt, max_tokens=max_tokens, min_chars=min_chars)
        if out and len(out) >= min_chars:
            return out
        # Tier 3: HF BART-CNN — shorter single-paragraph, but still grounded.
        bart_max = min(400, int(target_lines * 28) + 60)
        bart_min = max(40, int(target_lines * 12))
        hf_bart  = _hf_summarize(text, max_length=bart_max, min_length=bart_min)
        if hf_bart:
            print(f"  ⚠ summary fell back to BART-CNN (will be shorter, less analytical)")
            return _clean_summary_output(hf_bart)
        # Tier 4: extractive (no network).
        print("  ⚠ summary fell back to local extractive ranking")
        return _extractive_summary_fallback(text, target_sentences=target_lines)

    # ---- Map step (per-chunk) — instruction-following beats BART here too ----
    out = _hf_chat_summarize(text, CHUNK_SUMMARY_SYSTEM, max_tokens=400, min_chars=80)
    if out and len(out) >= 80:
        return out
    out = _claude_summarize(text, CHUNK_SUMMARY_SYSTEM, max_tokens=400)
    if out:
        return out
    hf_bart = _hf_summarize(text, max_length=180, min_length=80)
    if hf_bart:
        return _clean_summary_output(hf_bart)
    return _extractive_summary_fallback(text, target_sentences=6)


def generate_summary(text: str, max_length: int = 120, min_length: int = 40) -> str:
    """
    Generate a comprehensive, well-structured summary of the audio transcription.
    The summary LENGTH scales with the recording: ~3 lines per spoken minute, so a
    2-3 min clip gets ~8 lines and longer recordings get proportionally more (up to
    SUMMARY_MAX_LINES).
    Short text:    one comprehensive pass (Claude → HF chat → BART → extractive).
    Long text:     map-reduce — short per-chunk summaries in parallel, then ONE
                   comprehensive summary of the combined notes.
    """
    text = (text or "").strip()
    if len(text) < 30:
        return text or "Audio is too short to summarize."

    target_lines = _summary_target_lines(text)
    print(f"📐 Summary target: ~{target_lines} lines for {len(text.split())} words")

    # Short text: single comprehensive pass
    if len(text) <= LONG_TEXT_THRESHOLD:
        out = _summary_one_pass(text, comprehensive=True, target_lines=target_lines)
        print(f"✓ Comprehensive summary generated ({len(out)} chars, single pass)")
        return out

    # Long text: map-reduce with comprehensive reduce step
    chunks = _split_text_into_chunks(text, chunk_chars=4000)
    print(f"📝 Long transcript ({len(text)} chars) → map-reduce over {len(chunks)} chunks")

    # Map: per-chunk concise summaries in parallel
    with ThreadPoolExecutor(max_workers=min(4, len(chunks))) as ex:
        chunk_summaries = list(ex.map(
            lambda c: _summary_one_pass(c, comprehensive=False),
            chunks,
        ))

    combined = "\n\n".join(s for s in chunk_summaries if s).strip()

    # Reduce: ONE comprehensive multi-paragraph summary built from the chunk notes.
    # If the combined notes are still oversized, recursively reduce them in halves
    # so we never truncate.
    while len(combined) > 14000:
        mid = len(combined) // 2
        cut = combined.rfind("\n\n", 0, mid + 500) or mid
        left  = _summary_one_pass(combined[:cut], comprehensive=False)
        right = _summary_one_pass(combined[cut:], comprehensive=False)
        combined = (left + "\n\n" + right).strip()

    final = _summary_one_pass(combined, comprehensive=True, target_lines=target_lines)
    print(f"✓ Comprehensive summary generated ({len(final)} chars, map-reduce over {len(chunks)} chunks)")
    return final


def _extractive_summary_fallback(text: str, target_sentences: int = 8) -> str:
    """
    Score sentences by keyword density and return the top N in their original order,
    grouped into 2-3 paragraphs so the output reads cohesively. Used only when both
    Claude and HF tiers are unavailable.
    """
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text.strip()) if len(s.strip()) >= 15]
    if not sentences:
        return text[:1500].strip()
    if len(sentences) <= target_sentences:
        return " ".join(sentences)

    stop = {
        "the","a","an","and","or","but","is","are","was","were","be","been","being",
        "of","to","in","on","at","for","with","by","from","as","that","this","it","its",
        "i","you","he","she","we","they","them","us","my","your","our","their","his","her",
        "so","if","do","does","did","have","has","had","will","would","can","could","should",
        "may","might","what","who","when","where","why","how","not","no","yes","just","also",
        "than","then","there","very","really","like","because","about","into","over","under",
    }

    word_freq: dict = {}
    for s in sentences:
        for w in re.findall(r'\b[a-zA-Z]{3,}\b', s.lower()):
            if w not in stop:
                word_freq[w] = word_freq.get(w, 0) + 1

    scored = []
    for idx, s in enumerate(sentences):
        words = re.findall(r'\b[a-zA-Z]{3,}\b', s.lower())
        if not words:
            continue
        score = sum(word_freq.get(w, 0) for w in words if w not in stop) / max(1, len(words))
        scored.append((score, idx, s))

    if not scored:
        return " ".join(sentences[:target_sentences])

    scored.sort(key=lambda x: x[0], reverse=True)
    top = sorted(scored[:target_sentences], key=lambda x: x[1])
    chosen = [s for _, _, s in top]

    # Group into ~3 paragraphs to give the extractive output some structure
    if len(chosen) >= 6:
        third = max(2, len(chosen) // 3)
        paragraphs = [
            " ".join(chosen[:third]),
            " ".join(chosen[third:third * 2]),
            " ".join(chosen[third * 2:]),
        ]
        return "\n\n".join(p for p in paragraphs if p)
    return " ".join(chosen)


# ==================== Tiered Quiz (HF → Claude → local) ====================
def _quiz_type_counts(num_questions: int, question_type: str) -> Dict[str, int]:
    """
    Decide how many of each question type to generate.
    - A specific type ("mcq" | "true_false" | "fill_blank") → ALL questions of that type.
    - "all" (or anything else) → a balanced mix, MCQ-weighted (~40/30/30), that
      always includes every type when num_questions >= 3.
    """
    if question_type in ("mcq", "true_false", "fill_blank"):
        return {question_type: num_questions}
    base = num_questions // 3
    return {
        "mcq":        num_questions - 2 * base,  # remainder goes to MCQ (keeps it ~40%)
        "true_false": base,
        "fill_blank": base,
    }


def _build_quiz_prompts(text: str, num_questions: int, difficulty: str,
                        question_type: str = "all"):
    """Shared system + user prompts for both HF and Claude quiz generation.

    `question_type` controls the mix: "all" → balanced MCQ/True-False/Fill-blank,
    or a single type name → every question is that type.
    """
    difficulty_guidance = {
        "easy":   "straightforward recall; answers stated directly in the transcription",
        "medium": "requires understanding and paraphrasing — not just word-matching",
        "hard":   "requires inference, comparison, or synthesis from the transcription",
    }.get(difficulty, "requires understanding and paraphrasing")

    counts = _quiz_type_counts(num_questions, question_type)
    label_map = {"mcq": "MCQ", "true_false": "True/False", "fill_blank": "Fill-in-the-blank"}
    # Human-readable distribution line, e.g. "exactly 4 MCQ, 3 True/False, 3 Fill-in-the-blank".
    dist = ", ".join(f"exactly {n} {label_map[t]}" for t, n in counts.items() if n > 0)
    if question_type in ("mcq", "true_false", "fill_blank"):
        type_rule = (
            f"1. EVERY question MUST be of type \"{question_type}\" "
            f"({label_map[question_type]}). Generate {dist}. Do NOT include any other type."
        )
    else:
        type_rule = (
            f"1. Generate this EXACT mix of types — {dist}. You MUST include all three "
            "types in these amounts; do not return only one type."
        )

    system_prompt = (
        "You are an expert quiz creator who builds rigorous, fair quizzes from a "
        "given source text. Every question and every correct answer MUST be directly "
        "supported by the source text — never use outside knowledge or invent details. "
        "Distractors must be PLAUSIBLE but factually wrong according to the source. "
        "You FOLLOW the requested question-type counts EXACTLY. "
        "You respond with VALID JSON only — no markdown fences, no preamble, no commentary."
    )

    user_prompt = f"""Create exactly {num_questions} quiz questions from the transcription below.

DIFFICULTY: {difficulty.upper()} — {difficulty_guidance}

REQUIREMENTS:
{type_rule}
2. MCQ: exactly 4 options labelled "A) ...", "B) ...", "C) ...", "D) ...". Exactly ONE is correct.
3. True/False: exactly 2 options — "A) True" and "B) False".
4. Fill-in-the-blank: blank a KEY term/phrase with "_____". Exactly 4 options labelled A–D. Only ONE is correct.
5. "correct_answer" is a SINGLE LETTER (A, B, C, or D) that MATCHES one of the options you wrote.
6. Each question must be self-contained, unambiguous, and answerable from the transcription alone.
7. Each "explanation" quotes or paraphrases the specific part of the transcription that proves the answer.
8. Distractors must be CLEARLY wrong per the transcription, but plausible (not silly).
9. NEVER use placeholder words like "opposite_concept", "wrongTerm", "alternative", "other option", etc.
10. Do not repeat the same fact across questions.

OUTPUT: a single JSON array. Each item has exactly these keys:
  "question"        : the question text only (do NOT include "Q1" or type labels — the system adds them)
  "options"         : array of strings, each starting with "A) ", "B) ", etc.
  "correct_answer"  : "A" | "B" | "C" | "D"
  "type"            : "mcq" | "true_false" | "fill_blank"
  "explanation"     : 1–2 sentences quoting/paraphrasing the transcription

Respond with ONLY the JSON array — no prose, no fences.

<transcription>
{text[:6000]}
</transcription>

Generate the {num_questions} questions now:"""
    return system_prompt, user_prompt


def _parse_quiz_json(raw: str, num_questions: int, allowed_types: Optional[set] = None) -> list:
    """Strip fences, locate the JSON array, parse, and validate. Returns [] on failure."""
    if not raw:
        return []
    raw = re.sub(r'^```(?:json)?\s*', '', raw.strip())
    raw = re.sub(r'\s*```$', '', raw).strip()
    m = re.search(r'\[[\s\S]*\]', raw)
    if m:
        raw = m.group(0)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"Quiz JSON parse error: {e}")
        return []
    if not isinstance(data, list):
        return []
    return _validate_claude_quiz(data, num_questions, allowed_types)


def _build_quiz_dict(validated: list, difficulty: str, source: str) -> dict:
    return {
        "questions":  validated,
        "total":      len(validated),
        "difficulty": difficulty,
        "type":       source,
        "question_types": {
            "mcq":        sum(1 for q in validated if q["type"] == "mcq"),
            "true_false": sum(1 for q in validated if q["type"] == "true_false"),
            "fill_blank": sum(1 for q in validated if q["type"] == "fill_blank"),
        },
    }


def _sample_diverse_segments(text: str, target_chars: int = 6000, n_segments: int = 6) -> str:
    """
    Pick `n_segments` evenly-spaced excerpts across the transcript, joined with a
    separator. Used to keep the quiz prompt small for very long transcripts while
    still drawing questions from the WHOLE recording (not just the first 6K chars).
    """
    if len(text) <= target_chars:
        return text
    seg_len = max(400, target_chars // n_segments)
    if n_segments <= 1:
        return text[:target_chars]
    step = max(1, (len(text) - seg_len) // (n_segments - 1))
    parts = []
    for i in range(n_segments):
        start = min(i * step, len(text) - seg_len)
        # Snap to the nearest sentence boundary so excerpts read cleanly
        snippet = text[start:start + seg_len]
        first_period = snippet.find(". ")
        if 0 < first_period < seg_len // 3:
            snippet = snippet[first_period + 2:]
        parts.append(snippet.strip())
    return "\n\n[…]\n\n".join(parts)


# ---- Adaptive quiz size ----
# The number of questions scales with how long the recording is, capped by what
# the user requested. ~2 questions per spoken minute, so a 2-3 min clip yields ~5
# questions even when 10 are requested; a 5 min clip can use the full 10.
QUIZ_QUESTIONS_PER_MIN = float(os.environ.get("QUIZ_QUESTIONS_PER_MIN", "2"))
QUIZ_MIN_QUESTIONS     = int(os.environ.get("QUIZ_MIN_QUESTIONS", "3"))


def _quiz_target_questions(text: str, requested: int) -> int:
    """
    Pick how many questions to actually generate from the transcript size, never
    exceeding what the caller asked for. Speaking rate ≈ WORDS_PER_MINUTE, so a
    2-3 min clip (~300-450 words) lands on ~5 questions; longer recordings scale
    up toward `requested`. Short clips keep at least QUIZ_MIN_QUESTIONS (but never
    more than requested).
    """
    words        = len((text or "").split())
    minutes      = words / WORDS_PER_MINUTE if WORDS_PER_MINUTE else 0
    length_based = round(minutes * QUIZ_QUESTIONS_PER_MIN)
    effective    = min(requested, max(QUIZ_MIN_QUESTIONS, length_based))
    return max(1, min(effective, requested))


def generate_quiz_with_claude(
    text: str, num_questions: int = 5, difficulty: str = "medium",
    question_type: str = "all",
) -> dict:
    """
    Generate a high-quality quiz grounded in the transcription.
    Tier 1: Claude Sonnet            (fast + best quality + follows the type mix)
    Tier 2: Hugging Face chat model  (free fallback)
    Tier 3: Local enhanced generator (always works)

    Claude is first so the whole pipeline stays fast (the slow path was waiting on
    HF). `question_type` is enforced: "all" → balanced MCQ/True-False/Fill-blank;
    a single type → every question is that type.

    The number of questions scales with recording length (see
    `_quiz_target_questions`): `num_questions` is treated as the MAXIMUM, and a
    short 2-3 min clip is trimmed to ~5 even if 10 are requested.

    For very long transcripts (>LONG_TEXT_THRESHOLD chars), questions are sampled
    from across the entire recording instead of just the first 6K characters.
    """
    text = (text or "").strip()
    if len(text) < 50:
        return _build_quiz_dict([], difficulty, source="empty")

    question_type = (question_type or "all").lower().strip()
    if question_type not in ("all", "mcq", "true_false", "fill_blank"):
        question_type = "all"
    # Which types are allowed in the validated output (drops stray types from the model).
    allowed_types = ({"mcq", "true_false", "fill_blank"} if question_type == "all"
                     else {question_type})

    # Scale the question count to the recording length, capped by what was requested.
    requested     = num_questions
    num_questions = _quiz_target_questions(text, requested)
    if num_questions != requested:
        print(f"🎯 Quiz size scaled to recording: {requested} requested → {num_questions} "
              f"({len(text.split())} words)")

    # Long transcript: sample diverse segments so the quiz covers the whole audio
    if len(text) > LONG_TEXT_THRESHOLD:
        sampled = _sample_diverse_segments(text, target_chars=6000, n_segments=max(6, num_questions))
        print(f"🎯 Long transcript ({len(text)} chars) → sampling {len(sampled)} chars across the audio")
        prompt_text = sampled
    else:
        prompt_text = text

    system_prompt, user_prompt = _build_quiz_prompts(prompt_text, num_questions, difficulty, question_type)

    # Token budget scales with question count (~220 tokens/question) so we don't
    # wait on the model generating far more than needed. Bounds quiz latency.
    quiz_tokens = min(2500, 400 + num_questions * 220)

    # Tier 1: Claude (fast + reliable + follows the requested type mix)
    try:
        message = claude_client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=quiz_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        raw = message.content[0].text
        validated = _parse_quiz_json(raw, num_questions, allowed_types)
        if validated:
            print(f"✓ Quiz via Claude ({question_type}): {len(validated)} questions")
            return _build_quiz_dict(validated, difficulty, source="claude-knowledge-based-mixed")
        print("Claude quiz output failed validation — trying Hugging Face")
    except Exception as e:
        print(f"Claude quiz error: {e}")

    # Tier 2: Hugging Face chat
    hf_raw = _hf_chat(system_prompt, user_prompt, max_tokens=quiz_tokens, temperature=0.3)
    if hf_raw:
        validated = _parse_quiz_json(hf_raw, num_questions, allowed_types)
        if validated:
            print(f"✓ Quiz via Hugging Face ({HF_CHAT_MODEL}, {question_type}): {len(validated)} questions")
            return _build_quiz_dict(validated, difficulty, source="hf-knowledge-based-mixed")
        print("HF quiz output failed validation — falling back to local")

    # Tier 3: Local
    print("✓ Quiz via local generator")
    return generate_enhanced_quiz_fallback(text, num_questions, difficulty, question_type)


def _validate_claude_quiz(quiz_list: list, num_questions: int,
                          allowed_types: Optional[set] = None) -> list:
    """
    Validate Claude quiz output. Drops malformed items, normalises option labels,
    and guarantees that `correct_answer` actually points to one of the options.
    Items whose type is not in `allowed_types` (when given) are dropped, so a
    single-type request never leaks other question types into the result.
    Returns at most `num_questions` validated items, with Q-number/type labels prepended.
    """
    valid_types = allowed_types or {"mcq", "true_false", "fill_blank"}
    placeholder_words = {"opposite_concept", "wrongterm", "wrongterm1", "wrongterm2",
                         "wrongterm3", "alternative", "alternativeanswer", "otheroption"}

    cleaned: List[Dict] = []

    for q in quiz_list:
        if not isinstance(q, dict):
            continue
        if not all(k in q for k in ("question", "options", "correct_answer", "type", "explanation")):
            continue

        qtype = str(q.get("type", "")).lower().strip()
        if qtype not in valid_types:
            continue

        opts = q.get("options")
        if not isinstance(opts, list) or not opts:
            continue

        if qtype == "true_false" and len(opts) != 2:
            continue
        if qtype in ("mcq", "fill_blank") and len(opts) != 4:
            continue

        expected_letters = ["A", "B"] if qtype == "true_false" else ["A", "B", "C", "D"]
        cleaned_opts: List[str] = []
        ok = True
        for j, opt in enumerate(opts):
            if not isinstance(opt, str) or not opt.strip():
                ok = False
                break
            opt_text = opt.strip()
            letter = expected_letters[j]
            body = re.sub(r'^[A-Da-d]\s*[\)\.\:\-]\s*', '', opt_text).strip()
            if not body:
                ok = False
                break
            if body.lower().replace(" ", "") in placeholder_words:
                ok = False
                break
            cleaned_opts.append(f"{letter}) {body}")
        if not ok:
            continue

        ca = str(q.get("correct_answer", "")).strip().upper()[:1]
        if ca not in expected_letters:
            continue

        question_text = str(q.get("question", "")).strip()
        question_text = re.sub(r'^Q\d+\s*\[[^\]]*\]\s*:?\s*', '', question_text).strip()
        question_text = re.sub(r'^Q\d+\s*[:\.]\s*', '', question_text).strip()
        if not question_text:
            continue

        explanation = str(q.get("explanation", "")).strip() or "Based on the transcription."

        label = qtype.upper().replace("_", " ")
        cleaned.append({
            "question":       f"Q{len(cleaned) + 1} [{label}]: {question_text}",
            "options":        cleaned_opts,
            "correct_answer": ca,
            "type":           qtype,
            "explanation":    explanation,
        })

        if len(cleaned) >= num_questions:
            break

    return cleaned


# ==================== Local Fallback Quiz (kept in full) ====================
QUIZ_STOPWORDS = {
    "the","a","an","and","or","but","is","are","was","were","be","been","being",
    "of","to","in","on","at","for","with","by","from","as","that","this","it","its",
    "i","you","he","she","we","they","them","us","my","your","our","their","his","her",
    "so","if","do","does","did","have","has","had","will","would","can","cannot","could",
    "should","may","might","must","what","who","when","where","why","how","not","no",
    "yes","just","also","than","then","there","very","really","like","because","about",
    "into","over","under","through","during","before","after","while","since","until",
    "most","more","much","many","some","any","all","each","every","one","two","three",
    "though","although","however","therefore","thus","hence","moreover","further",
    "yeah","okay","ok","um","uh","hmm","well","actually","basically","kind","sort",
    "going","gonna","wanna","stuff","things","thing","good","bad","nice","new","old",
    "let","lets","make","made","get","got","take","took","know","knew","see","saw",
    "say","said","tell","told","talk","talks","talking","point","points","topic",
    "course","chapter","lesson","video","audio","today","tomorrow",
}


def extract_key_facts(text: str) -> List[Dict]:
    """Extract key facts, concepts, and relationships from text"""
    raw = [s.strip() for s in re.split(r'[.!?]+', text) if len(s.strip()) > 20]
    # Drop sentences that are mostly filler (no real content words)
    sentences = []
    for s in raw:
        content_words = [w for w in re.findall(r'\b[a-zA-Z]{4,}\b', s)
                         if w.lower() not in QUIZ_STOPWORDS]
        if len(content_words) >= 3:
            sentences.append(s)
    if not sentences:
        sentences = raw

    number_pattern  = r'\b\d+(?:\.\d+)?(?:\s*(?:percent|%|million|billion|thousand|years?|days?|months?))?\b'
    comparison_words = ['more', 'less', 'better', 'worse', 'higher', 'lower', 'greater', 'smaller', 'faster', 'slower']
    cause_words      = ['because', 'due to', 'leads to', 'causes', 'results in', 'therefore', 'thus', 'consequently']
    definition_words = ['is', 'are', 'was', 'were', 'refers to', 'means', 'defined as', 'known as']

    facts = []
    for sentence in sentences:
        fact = {
            'sentence': sentence,
            'type': 'general',
            'key_terms': [],
            'numbers': [],
            'relationships': [],
        }

        numbers = re.findall(number_pattern, sentence)
        if numbers:
            fact['numbers'] = numbers
            fact['type']    = 'numerical'

        for w in definition_words:
            if f' {w} ' in sentence.lower():
                fact['type'] = 'definition'
                break

        for w in cause_words:
            if w in sentence.lower():
                fact['type'] = 'cause_effect'
                break

        for w in comparison_words:
            if f' {w} ' in sentence.lower():
                fact['type'] = 'comparison'
                break

        # Robust key-term extraction:
        # - strip punctuation, drop short words and stopwords (case-insensitive)
        # - prefer multi-syllable / longer words
        # - never pick the first word of the sentence (avoids "And", "The", etc.)
        seen = set()
        tokens = sentence.split()
        candidates: List[str] = []
        for i, raw_w in enumerate(tokens):
            w = re.sub(r'[^a-zA-Z]', '', raw_w)
            if not w or len(w) < 5:
                continue
            wl = w.lower()
            if wl in QUIZ_STOPWORDS:
                continue
            if i == 0 and w[0].isupper() and not any(c.isupper() for c in w[1:]):
                # First-word capitalisation only — likely a sentence starter, not a proper noun
                continue
            if wl in seen:
                continue
            seen.add(wl)
            candidates.append(w)
        # Prefer longer or capitalised (proper-noun-like) terms first
        candidates.sort(key=lambda t: (t[0].isupper(), len(t)), reverse=True)
        fact['key_terms'] = candidates[:5]

        facts.append(fact)

    return facts


def _trim_option(s: str, limit: int = 180) -> str:
    """Keep options readable but never cut mid-word. No trailing '...'."""
    s = " ".join(s.split())
    if len(s) <= limit:
        return s
    cut = s.rfind(" ", 0, limit)
    if cut < limit * 0.6:
        cut = limit
    return s[:cut].rstrip(",;:- ")


def generate_mcq_question(fact: Dict, all_facts: List[Dict], difficulty: str) -> Optional[Dict]:
    """Generate a Multiple Choice Question grounded in `fact`."""
    sentence  = fact['sentence']
    key_terms = fact['key_terms']
    if not key_terms or not sentence:
        return None

    target_term = key_terms[0]  # already sorted by salience

    if difficulty == "easy":
        question = f"What does the audio say about \"{target_term}\"?"
    elif difficulty == "medium":
        question = f"Which statement best matches what the audio says about \"{target_term}\"?"
    else:
        question = f"According to the audio, which of the following correctly describes \"{target_term}\"?"

    correct_answer = _trim_option(sentence)

    # Pick distractors from OTHER facts whose sentences don't contain the target term
    pool = []
    for other in all_facts:
        if other is fact:
            continue
        sent = other.get('sentence', '')
        if not sent:
            continue
        if target_term.lower() in sent.lower():
            continue  # would make distractor accidentally correct
        if sent == sentence:
            continue
        pool.append(_trim_option(sent))

    # Deduplicate while preserving order
    seen = set()
    distractors = []
    for d in pool:
        if d in seen or d == correct_answer:
            continue
        seen.add(d)
        distractors.append(d)
        if len(distractors) >= 3:
            break

    # If still short, generate plausible-but-wrong neutral distractors
    generic = [
        f"The audio does not connect \"{target_term}\" to the topic discussed.",
        f"\"{target_term}\" is mentioned only as an unrelated example.",
        f"The audio describes \"{target_term}\" as something the speaker disagrees with.",
        f"The audio claims \"{target_term}\" is irrelevant to the main argument.",
    ]
    random.shuffle(generic)
    for g in generic:
        if len(distractors) >= 3:
            break
        if g not in distractors and g != correct_answer:
            distractors.append(g)

    if len(distractors) < 3:
        return None  # not enough material for an MCQ

    options_raw = [correct_answer] + distractors[:3]
    random.shuffle(options_raw)

    options = [f"{chr(65 + i)}) {opt}" for i, opt in enumerate(options_raw)]
    correct_idx    = options_raw.index(correct_answer)
    correct_letter = chr(65 + correct_idx)

    return {
        "question":       question,
        "options":        options,
        "correct_answer": correct_letter,
        "type":           "mcq",
        "explanation":    f"The audio states: \"{sentence}\"",
    }


def generate_true_false_question(fact: Dict, difficulty: str) -> Dict:
    """Generate a True/False Question"""
    sentence = fact['sentence']
    is_true  = random.choice([True, False])

    if is_true:
        question       = f"True or False: {sentence}"
        correct_answer = "True"
        explanation    = "This statement is TRUE. It accurately reflects the information provided."
    else:
        modified = None
        for old, new in (
            (' is not ', ' is '),
            (' are not ', ' are '),
            (' was not ', ' was '),
            (' were not ', ' were '),
            (' cannot ', ' can '),
            (' is ', ' is not '),
            (' are ', ' are not '),
            (' was ', ' was not '),
            (' were ', ' were not '),
            (' can ', ' cannot '),
            (' will ', ' will not '),
            (' has ', ' does not have '),
            (' have ', ' do not have '),
        ):
            if old in sentence.lower():
                # Apply case-insensitively while preserving the rest of the sentence
                idx = sentence.lower().find(old)
                modified = sentence[:idx] + new + sentence[idx + len(old):]
                break
        if not modified:
            modified = "Not " + sentence[0].lower() + sentence[1:] if sentence else sentence

        question       = f"True or False: {modified}"
        correct_answer = "False"
        explanation    = f"This statement is FALSE. The actual information states: '{sentence}'"

    return {
        "question":       question,
        "options":        ["A) True", "B) False"],
        "correct_answer": "A" if correct_answer == "True" else "B",
        "type":           "true_false",
        "explanation":    explanation,
    }


def generate_fill_blank_question(fact: Dict, difficulty: str, all_facts: Optional[List[Dict]] = None) -> Optional[Dict]:
    """Generate a Fill in the Blank Question with informative distractors drawn from
    the wider transcription, not from the same sentence."""
    sentence = fact['sentence']
    words    = sentence.split()
    if len(words) < 5:
        return None
    if not fact.get('key_terms'):
        return None

    # Pick a meaningful blank word — prefer key_terms (already stopword-filtered),
    # falling back to longest content word
    candidates = list(fact['key_terms'])
    if not candidates:
        candidates = [re.sub(r'[^a-zA-Z]', '', w) for w in words
                      if len(re.sub(r'[^a-zA-Z]', '', w)) > 5
                      and re.sub(r'[^a-zA-Z]', '', w).lower() not in QUIZ_STOPWORDS]
    if not candidates:
        return None

    correct_answer = candidates[0]

    # Replace ONLY whole-word occurrences (case-insensitive)
    pattern = re.compile(rf'\b{re.escape(correct_answer)}\b', re.IGNORECASE)
    if not pattern.search(sentence):
        return None
    question_text  = pattern.sub("_____", sentence, count=1)
    question       = f"Fill in the blank: {question_text}"

    # Build distractors:
    #  - numerical: scale the number
    #  - else: pick informative key_terms from OTHER facts (different word, similar role)
    distractors: List[str] = []
    if fact.get('type') == 'numerical' and fact.get('numbers'):
        try:
            base_num    = float(re.findall(r'\d+(?:\.\d+)?', correct_answer)[0])
            candidates_n = [str(int(base_num * 2)), str(int(base_num / 2) or 1),
                            str(int(base_num + 10)), str(int(base_num - 5) or 1)]
            for c in candidates_n:
                if c != correct_answer and c not in distractors:
                    distractors.append(c)
                if len(distractors) >= 3:
                    break
        except Exception:
            distractors = ['100', '50', '25']

    if len(distractors) < 3:
        # Pull terms from the wider transcription
        wider_terms: List[str] = []
        for other in (all_facts or []):
            if other is fact:
                continue
            for t in other.get('key_terms', []):
                if t.lower() == correct_answer.lower():
                    continue
                if t.lower() in QUIZ_STOPWORDS:
                    continue
                if any(t.lower() == d.lower() for d in distractors):
                    continue
                wider_terms.append(t)
        random.shuffle(wider_terms)
        for t in wider_terms:
            if len(distractors) >= 3:
                break
            distractors.append(t)

    # Last-resort generic distractors (only if we still don't have 3)
    generic_pool = [
        'information', 'evidence', 'reasoning', 'analysis', 'judgement',
        'argument', 'context', 'principle', 'framework', 'mechanism',
    ]
    random.shuffle(generic_pool)
    for d in generic_pool:
        if len(distractors) >= 3:
            break
        if d.lower() != correct_answer.lower() and d not in distractors:
            distractors.append(d)

    distractors = distractors[:3]

    options = [f"A) {correct_answer}"] + [f"{chr(66+i)}) {d}" for i, d in enumerate(distractors)]
    random.shuffle(options)

    correct_idx    = next(i for i, o in enumerate(options) if correct_answer in o)
    correct_letter = chr(65 + correct_idx)

    return {
        "question":       question,
        "options":        options,
        "correct_answer": correct_letter,
        "type":           "fill_blank",
        "explanation":    f"The correct answer is '{correct_answer}'. This completes the statement accurately.",
    }


def generate_enhanced_quiz_fallback(text: str, num_questions: int = 5, difficulty: str = "hard",
                                    question_type: str = "all") -> dict:
    """Enhanced local fallback quiz — runs in <1 s, no API needed.
    Honours `question_type`: "all" → balanced mix; a single type → only that type."""
    facts = extract_key_facts(text)

    if len(facts) < num_questions:
        num_questions = max(1, len(facts))

    # Per-type targets from the requested mix (single type → only that type).
    counts  = _quiz_type_counts(num_questions, (question_type or "all").lower().strip())
    num_mcq = counts.get("mcq", 0)
    num_tf  = counts.get("true_false", 0)
    num_fib = counts.get("fill_blank", 0)

    questions:  List[Dict] = []
    used_facts: set        = set()

    for fact in facts:
        if len([q for q in questions if q['type'] == 'mcq']) >= num_mcq:
            break
        if id(fact) in used_facts:
            continue
        q = generate_mcq_question(fact, facts, difficulty)
        if q:
            questions.append(q)
            used_facts.add(id(fact))

    for fact in facts:
        if len([q for q in questions if q['type'] == 'true_false']) >= num_tf:
            break
        if id(fact) in used_facts:
            continue
        q = generate_true_false_question(fact, difficulty)
        if q:
            questions.append(q)
            used_facts.add(id(fact))

    for fact in facts:
        if len([q for q in questions if q['type'] == 'fill_blank']) >= num_fib:
            break
        if id(fact) in used_facts:
            continue
        q = generate_fill_blank_question(fact, difficulty, facts)
        if q:
            questions.append(q)
            used_facts.add(id(fact))

    random.shuffle(questions)

    for i, q in enumerate(questions, 1):
        label       = q['type'].upper().replace('_', ' ')
        q['question'] = f"Q{i} [{label}]: {q['question']}"

    final = questions[:num_questions]
    return {
        "questions": final,
        "total":     len(final),
        "difficulty": difficulty,
        "type":      "knowledge-based-mixed-format",
        "question_types": {
            "mcq":        sum(1 for q in final if q['type'] == 'mcq'),
            "true_false": sum(1 for q in final if q['type'] == 'true_false'),
            "fill_blank": sum(1 for q in final if q['type'] == 'fill_blank'),
        },
    }


# ==================== Claude-Powered Chat Q&A (~500 ms) ====================
CHAT_STOPWORDS = {
    "what", "when", "where", "who", "why", "how", "is", "are", "was", "were",
    "the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "or", "but",
    "can", "you", "me", "tell", "explain", "about", "does", "do", "did", "has",
    "have", "had", "please", "could", "would", "should", "it", "its", "this",
    "that", "there", "then", "than", "so", "if", "be", "been", "being", "will",
    "from", "by", "with", "as", "up", "into", "through", "during", "before",
    "after", "your", "my", "our", "their", "his", "her", "which", "while",
    "give", "list", "describe", "define", "mentioned", "audio", "recording",
    "transcript", "transcription", "lecture",
}


CHAT_SYSTEM_INSTRUCTIONS = (
    "You are an Audio Assistant answering questions about a recorded audio. "
    "Ground every answer in the provided transcription — never invent or "
    "infer facts that are not stated. "
    "If the answer is not in the transcription, say honestly that the audio "
    "does not cover it, and suggest a related question the user could ask.\n\n"
    "RESPONSE FORMAT (always follow this):\n"
    "1. Begin with a one-line **bold heading** that names the question's topic.\n"
    "2. Follow with a short structured answer using bullet points (`- `) for "
    "lists, or 2–4 short paragraphs for explanations.\n"
    "3. Use **bold** for the most important term/phrase in the answer.\n"
    "4. If quoting the audio, wrap the quote in double quotes.\n"
    "5. Keep the entire answer under ~180 words unless the user asks for more.\n"
    "6. Tailor the structure to the question:\n"
    "   - 'main topics / what it covers' → bulleted list of distinct topics.\n"
    "   - 'key points / explain simply' → 3–5 short bullets in plain language.\n"
    "   - 'most important for an exam' → numbered priority list (1., 2., 3.) "
    "with one short reason each.\n"
    "   - 'what is X / define X' → one-sentence definition then a short example "
    "from the audio.\n"
    "Always vary the answer for each different question — never return the same "
    "content for two different questions."
)


def answer_question_from_context(
    question: str, transcription: str, summary: str, history: list
) -> str:
    """
    Answer a user question grounded in the audio transcription.
    Tier 1: Hugging Face chat model
    Tier 2: Claude Sonnet (with prompt-cached transcription for fast follow-ups)
    Tier 3: Local intent-routed fallback
    """
    transcription = (transcription or "").strip()
    question      = (question or "").strip()

    if len(transcription) < 5:
        return "No audio transcription is available. Please process an audio file first."
    if not question:
        return "Please type a question about the audio."

    print(f"💬 Processing chat question: {question[:80]}...")

    # Frontend pushes the new user message into history before sending, so the
    # last entry may equal the current question. Drop the duplicate.
    hist = list(history or [])
    if hist and hist[-1].get("role") == "user" and \
       (hist[-1].get("content") or "").strip() == question:
        hist = hist[:-1]
    hist = hist[-6:]

    # ---------- Tier 1: Hugging Face chat ----------
    hf_system = (
        f"{CHAT_SYSTEM_INSTRUCTIONS}\n\n"
        f"AUDIO TRANSCRIPTION (your only source of truth):\n{transcription[:6000]}\n\n"
        f"AUDIO SUMMARY (for quick reference):\n"
        f"{(summary or '').strip() or '(no summary available)'}"
    )
    hf_answer = _hf_chat(hf_system, question, history=hist, max_tokens=500, temperature=0.4)
    if hf_answer:
        print(f"✓ Chat reply via Hugging Face ({HF_CHAT_MODEL}, {len(hf_answer)} chars)")
        return hf_answer

    # ---------- Tier 2: Claude (with prompt-cached transcription) ----------
    system_blocks = [
        {"type": "text", "text": CHAT_SYSTEM_INSTRUCTIONS},
        {
            "type": "text",
            "text": (
                "AUDIO TRANSCRIPTION (your only source of truth):\n"
                f"{transcription[:8000]}\n\n"
                "AUDIO SUMMARY (for quick reference):\n"
                f"{(summary or '').strip() or '(no summary available)'}"
            ),
            "cache_control": {"type": "ephemeral"},
        },
    ]

    claude_messages: list = []
    for turn in hist:
        role    = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            claude_messages.append({"role": role, "content": content})
    while claude_messages and claude_messages[0]["role"] != "user":
        claude_messages.pop(0)
    claude_messages.append({"role": "user", "content": question})

    try:
        response = claude_client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=500,
            system=system_blocks,
            messages=claude_messages,
        )
        answer = response.content[0].text.strip()
        if answer:
            print(f"✓ Chat reply via Claude ({len(answer)} chars)")
            return answer
    except Exception as e:
        print(f"Claude chat error: {e}")

    # ---------- Tier 3: Local intent-routed fallback ----------
    print("✓ Chat reply via local fallback")
    return _local_chat_fallback(question, transcription, summary)


def _rank_sentences_by_keyword_density(sentences: List[str], top_k: int = 5) -> List[str]:
    """Score sentences by how many distinct content keywords they share with the rest."""
    if not sentences:
        return []
    freq: dict = {}
    for s in sentences:
        for w in re.findall(r'\b[a-zA-Z]{4,}\b', s.lower()):
            if w not in CHAT_STOPWORDS and w not in QUIZ_STOPWORDS:
                freq[w] = freq.get(w, 0) + 1
    scored = []
    for idx, s in enumerate(sentences):
        words = re.findall(r'\b[a-zA-Z]{4,}\b', s.lower())
        if not words:
            continue
        score = sum(freq.get(w, 0) for w in words if w not in CHAT_STOPWORDS) / max(1, len(words))
        scored.append((score, idx, s))
    scored.sort(key=lambda x: x[0], reverse=True)
    chosen = sorted(scored[:top_k], key=lambda x: x[1])
    return [s for _, _, s in chosen]


def _extract_topic_terms(sentences: List[str], top_k: int = 6) -> List[str]:
    """Pull the most-mentioned multi-syllable terms (likely topics)."""
    freq: dict = {}
    for s in sentences:
        for w in re.findall(r'\b[A-Za-z][a-zA-Z\-]{4,}\b', s):
            wl = w.lower()
            if wl in CHAT_STOPWORDS or wl in QUIZ_STOPWORDS:
                continue
            freq[w] = freq.get(w, 0) + 1
    ordered = sorted(freq.items(), key=lambda kv: (-kv[1], -len(kv[0])))
    out, seen = [], set()
    for w, _ in ordered:
        wl = w.lower()
        if wl in seen:
            continue
        seen.add(wl)
        out.append(w)
        if len(out) >= top_k:
            break
    return out


def _local_chat_fallback(question: str, transcription: str, summary: str) -> str:
    """
    Intent-routed local fallback. Different question intents produce different
    structured answers, so two distinct suggested questions never return the same text.
    """
    q_lower   = question.lower().strip()
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', transcription) if len(s.strip()) >= 15]

    # Intent 1: explicit summary
    if any(t in q_lower for t in ["summarize", "summary", "overview", "gist", "brief", "tl;dr"]):
        body = summary.strip() if summary and len(summary.strip()) > 20 \
            else " ".join(_rank_sentences_by_keyword_density(sentences, 3)) or " ".join(sentences[:3])
        return f"**Summary of the audio**\n\n{body}"

    # Intent 2: main topics / what is covered
    if any(t in q_lower for t in ["main topic", "topics covered", "what topics", "what does the audio cover",
                                  "what is covered", "what covers", "subject", "subjects",
                                  "what is this about", "what's this about"]):
        topics = _extract_topic_terms(sentences, 6)
        if topics:
            lines = [f"- **{t}**" for t in topics]
            return "**Main topics covered**\n\n" + "\n".join(lines)
        return "**Main topics covered**\n\n- The audio is too short to extract distinct topics."

    # Intent 3: key points / explain simply
    if any(t in q_lower for t in ["key point", "key points", "main point", "main points",
                                  "explain", "in simple", "simply", "highlight", "highlights",
                                  "takeaway", "takeaways"]):
        top = _rank_sentences_by_keyword_density(sentences, 5)
        lines = [f"- {s}" for s in top]
        return "**Key points (in plain language)**\n\n" + ("\n".join(lines) or "- No clear points detected.")

    # Intent 4: most important / for exam / study
    if any(t in q_lower for t in ["most important", "important for", "exam", "test", "study",
                                  "remember", "memorise", "memorize", "priority"]):
        top = _rank_sentences_by_keyword_density(sentences, 3)
        if not top:
            return "**Exam priorities**\n\n1. The audio is too short to identify exam-worthy points."
        lines = [f"{i+1}. {s}" for i, s in enumerate(top)]
        return "**Most important points to remember for an exam**\n\n" + "\n".join(lines)

    # Intent 5: definition (what is X / define X / who is X)
    m = re.search(r'\b(what is|what are|define|definition of|who is|who are)\b\s+(.{2,60})', q_lower)
    if m:
        target = m.group(2).strip(" ?.")
        hits = [s for s in sentences if target.lower() in s.lower()]
        if hits:
            quote = hits[0]
            return f"**About \"{target}\"**\n\n- {quote}"
        return f"**About \"{target}\"**\n\n- The audio does not specifically define or describe \"{target}\"."

    # Intent 6: keyword match
    q_words = [w for w in re.findall(r'\b[a-zA-Z]{3,}\b', q_lower) if w not in CHAT_STOPWORDS]
    if q_words:
        scored = []
        for s in sentences:
            sl    = s.lower()
            score = sum(1 for w in q_words if w in sl)
            if score:
                scored.append((score, s))
        scored.sort(key=lambda x: -x[0])
        top = [s for _, s in scored[:4]]
        if top:
            return "**Relevant excerpts from the audio**\n\n" + "\n".join(f"- {s}" for s in top)

    return (
        "**No direct answer in this audio**\n\n"
        f"- The recording opens with: \"{sentences[0] if sentences else ''}\"\n"
        "- Try asking: \"What are the main topics?\", \"Summarise the audio\", "
        "or \"What does the audio say about [specific term]?\""
    )


# ==================== Audio File Helpers ====================
def load_wav_file(file_path: str, target_sr: int = 16000) -> np.ndarray:
    """Load WAV file and return a float32 numpy array resampled to target_sr."""
    with wave.open(file_path, 'rb') as wf:
        channels     = wf.getnchannels()
        sample_width = wf.getsampwidth()
        framerate    = wf.getframerate()
        frames       = wf.readframes(wf.getnframes())

    if sample_width == 1:
        audio = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
        audio = (audio - 128) / 128.0
    elif sample_width == 2:
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        audio = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width: {sample_width}")

    if channels >= 2:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if framerate != target_sr:
        duration      = len(audio) / framerate
        target_length = int(duration * target_sr)
        indices       = np.linspace(0, len(audio) - 1, target_length)
        audio         = np.interp(indices, np.arange(len(audio)), audio)

    return audio.astype(np.float32)


async def cleanup_file_delayed(file_path: str, delay: int = 30):
    """Delete temporary file after delay seconds."""
    await asyncio.sleep(delay)
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
            print(f"✓ Cleaned up: {file_path}")
    except Exception as e:
        print(f"Cleanup error: {e}")


async def stream_upload_to_disk(upload_file: UploadFile, dest_path: str,
                                 chunk_bytes: int = 1024 * 1024) -> int:
    """
    Stream the upload to disk in `chunk_bytes` chunks instead of loading
    the entire file into memory with `await file.read()`. Critical for large
    audio files (600MB+) — keeps RAM usage flat and avoids stalling the event loop.
    Returns total bytes written.
    """
    total = 0
    with open(dest_path, "wb") as fh:
        while True:
            chunk = await upload_file.read(chunk_bytes)
            if not chunk:
                break
            fh.write(chunk)
            total += len(chunk)
    return total


def _split_wav_into_chunks(wav_path: str, chunk_seconds: int) -> List[str]:
    """
    Split a WAV file into ~chunk_seconds parts using only the stdlib `wave`
    module (no ffmpeg dependency). Returns a list of chunk file paths.
    Returns [wav_path] (no split) for short files.
    """
    chunks: List[str] = []
    with wave.open(wav_path, "rb") as wf:
        framerate    = wf.getframerate()
        channels     = wf.getnchannels()
        sampwidth    = wf.getsampwidth()
        nframes      = wf.getnframes()
        duration_sec = nframes / framerate if framerate else 0

        if duration_sec <= chunk_seconds * 1.4:
            return [wav_path]

        frames_per_chunk = chunk_seconds * framerate
        idx = 0
        while True:
            frames = wf.readframes(frames_per_chunk)
            if not frames:
                break
            out_path = f"{wav_path}.part{idx:03d}.wav"
            with wave.open(out_path, "wb") as out:
                out.setnchannels(channels)
                out.setsampwidth(sampwidth)
                out.setframerate(framerate)
                out.writeframes(frames)
            chunks.append(out_path)
            idx += 1
    return chunks


def _fw_transcribe_chunk(audio_path: str, language: Optional[str] = None) -> tuple:
    """Single-chunk transcribe with faster-whisper. Returns (text, language)."""
    segments, info = fw_model.transcribe(
        audio_path,
        beam_size=1,
        best_of=1,
        temperature=0,
        condition_on_previous_text=False,
        without_timestamps=True,
        vad_filter=True,           # built-in Silero VAD — skips silence fast
        language=language,         # if set, skips the language-detect pass per chunk
    )
    text_parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
    return " ".join(text_parts).strip(), info.language


def _ow_transcribe(tmp_file_path: str) -> dict:
    """openai-whisper fallback when faster-whisper is unavailable."""
    WHISPER_OPTS = dict(
        fp16=False, condition_on_previous_text=False, temperature=0,
        beam_size=1, best_of=1, without_timestamps=True,
        compression_ratio_threshold=2.4, no_speech_threshold=0.6,
    )
    try:
        return whisper_model.transcribe(tmp_file_path, **WHISPER_OPTS)
    except FileNotFoundError:
        audio = load_wav_file(tmp_file_path, target_sr=16000)
        return whisper_model.transcribe(audio, **WHISPER_OPTS)


def _transcribe_file(tmp_file_path: str) -> dict:
    """
    Smart transcription:
      - faster-whisper preferred (4× faster than openai-whisper on CPU via int8)
      - long files split into WHISPER_CHUNK_SECONDS chunks, transcribed in parallel
      - falls back to openai-whisper if faster-whisper isn't installed
    Returns {"text": str, "language": str}.
    """
    if not fw_model:
        return _ow_transcribe(tmp_file_path)

    duration = _get_duration(tmp_file_path) or 0

    # Short audio: single pass, no chunking overhead
    if duration <= WHISPER_CHUNK_SECONDS * 1.4:
        text, lang = _fw_transcribe_chunk(tmp_file_path)
        return {"text": text, "language": lang or "unknown"}

    # Long audio: chunk + parallel
    print(f"  ⏱ Long audio ({duration}s) → chunking into {WHISPER_CHUNK_SECONDS}s parts")
    try:
        chunk_paths = _split_wav_into_chunks(tmp_file_path, WHISPER_CHUNK_SECONDS)
    except Exception as e:
        print(f"  Chunk split failed ({e}) — falling back to single pass")
        text, lang = _fw_transcribe_chunk(tmp_file_path)
        return {"text": text, "language": lang or "unknown"}

    if len(chunk_paths) == 1:
        text, lang = _fw_transcribe_chunk(chunk_paths[0])
        return {"text": text, "language": lang or "unknown"}

    print(f"  ⏱ Transcribing {len(chunk_paths)} chunks × ≤{WHISPER_MAX_PARALLEL} parallel workers")

    # Detect language on first chunk only — pass it to other chunks to skip detection
    first_text, detected_lang = _fw_transcribe_chunk(chunk_paths[0])
    chunk_texts: List[Optional[str]] = [None] * len(chunk_paths)
    chunk_texts[0] = first_text

    if len(chunk_paths) > 1:
        with ThreadPoolExecutor(max_workers=WHISPER_MAX_PARALLEL) as ex:
            future_to_idx = {
                ex.submit(_fw_transcribe_chunk, p, detected_lang): i
                for i, p in enumerate(chunk_paths) if i != 0
            }
            for fut in as_completed(future_to_idx):
                idx = future_to_idx[fut]
                try:
                    text, _ = fut.result()
                    chunk_texts[idx] = text
                except Exception as e:
                    print(f"  Chunk {idx} failed: {e}")
                    chunk_texts[idx] = ""

    # Cleanup chunk files (don't delete the original)
    for p in chunk_paths:
        if p != tmp_file_path:
            try:    os.remove(p)
            except: pass

    full_text = " ".join((t or "").strip() for t in chunk_texts).strip()
    return {"text": full_text, "language": detected_lang or "unknown"}


def _get_duration(file_path: str) -> Optional[int]:
    try:
        with wave.open(file_path, 'rb') as wf:
            return int(wf.getnframes() / wf.getframerate())
    except Exception:
        return None


# ==================== Pydantic Models ====================
class ChatMessage(BaseModel):
    role:    str
    content: str


class ChatRequest(BaseModel):
    message:        str
    transcription:  str
    summary:        Optional[str]              = ""
    history:        Optional[List[ChatMessage]] = []


# ============================================================
#  Routes
# ============================================================

@app.get("/")
async def root(request: Request):
    """Serve welcome page"""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/register")
async def register_page(request: Request):
    """Serve registration page"""
    return templates.TemplateResponse("register.html", {"request": request})


@app.get("/login")
async def login_page(request: Request, db: Session = Depends(get_db)):
    """Serve login page"""
    user = await get_current_user(request, db)
    if user:
        return RedirectResponse(url="/dashboard", status_code=302)
    return templates.TemplateResponse("login.html", {"request": request})


@app.get("/dashboard")
async def dashboard(request: Request, db: Session = Depends(get_db)):
    """Serve transcription dashboard"""
    user = await get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    return templates.TemplateResponse("dashboard.html", {"request": request, "username": user.username})


# ---- Auth endpoints ----

@app.post("/api/register")
async def register(
    username: str = Form(...),
    email:    str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db),
):
    """Register new user"""
    try:
        if len(username) < 3:
            raise HTTPException(status_code=400, detail="Username must be at least 3 characters")
        if len(password) < 6:
            raise HTTPException(status_code=400, detail="Password must be at least 6 characters")
        if "@" not in email or "." not in email:
            raise HTTPException(status_code=400, detail="Invalid email")

        if db.query(User).filter(User.username == username).first():
            raise HTTPException(status_code=400, detail="Username already exists")
        if db.query(User).filter(User.email == email).first():
            raise HTTPException(status_code=400, detail="Email already registered")

        new_user = User(
            username=username, email=email,
            hashed_password=hash_password(password), is_active=True,
        )
        db.add(new_user)
        db.commit()
        db.refresh(new_user)

        print(f"✓ User registered: {username}")
        return JSONResponse(content={"message": "Registration successful", "username": username})

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        print(f"Registration error: {e}")
        raise HTTPException(status_code=500, detail="Registration failed")


@app.post("/api/login")
async def login(
    username: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db),
):
    """Login user"""
    try:
        user = db.query(User).filter(User.username == username).first()
        if not user or not user.is_active:
            raise HTTPException(status_code=401, detail="Invalid username or password")
        if not verify_password(password, user.hashed_password):
            raise HTTPException(status_code=401, detail="Invalid username or password")

        access_token = create_access_token(data={"sub": username})
        print(f"✓ User logged in: {username}")

        response = JSONResponse(content={"message": "Login successful", "username": username})
        response.set_cookie(
            key="access_token", value=access_token,
            httponly=True, max_age=ACCESS_TOKEN_EXPIRE_MINUTES * 60, samesite="lax",
        )
        return response

    except HTTPException:
        raise
    except Exception as e:
        print(f"Login error: {e}")
        raise HTTPException(status_code=500, detail="Login failed")


@app.post("/api/logout")
async def logout():
    """Logout user"""
    response = JSONResponse(content={"message": "Logout successful"})
    response.delete_cookie("access_token")
    return response


@app.get("/api/me")
async def get_me(request: Request, db: Session = Depends(get_db)):
    """Get current user info"""
    user = await get_current_user(request, db)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return {
        "id":         user.id,
        "username":   user.username,
        "email":      user.email,
        "created_at": user.created_at.isoformat(),
    }


# ---- Summarize ----

@app.post("/api/summarize")
async def summarize_text(
    request:          Request,
    text:             str = Form(...),
    transcription_id: int = Form(None),
    db: Session = Depends(get_db),
):
    """Generate summary via Claude"""
    user = await get_current_user(request, db)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")

    try:
        if not text or len(text.strip()) < 10:
            raise HTTPException(status_code=400, detail="Text too short")

        print(f"📝 Generating Claude summary for {user.username}...")
        loop    = asyncio.get_event_loop()
        summary = await loop.run_in_executor(None, generate_summary, text)
        print(f"✓ Summary generated: {len(summary)} characters")

        if transcription_id:
            tr = db.query(Transcription).filter(
                Transcription.id      == transcription_id,
                Transcription.user_id == user.id,
            ).first()
            if tr:
                tr.summary = summary
                db.commit()
                print("✓ Summary saved to database")

        return JSONResponse(content={
            "summary":         summary,
            "original_length": len(text),
            "summary_length":  len(summary),
        })

    except HTTPException:
        raise
    except Exception as e:
        print(f"Summarization error: {e}")
        raise HTTPException(status_code=500, detail=f"Summarization failed: {str(e)}")


# ---- Transcribe ----

@app.post("/transcribe")
async def transcribe_audio(
    request: Request,
    file:    UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """Transcribe audio file"""
    user = await get_current_user(request, db)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")

    tmp_file_path = None
    try:
        timestamp     = datetime.now().strftime("%Y%m%d_%H%M%S")
        tmp_file_path = os.path.join(tempfile.gettempdir(), f"audio_{user.username}_{timestamp}.wav")

        # Stream upload to disk in 1MB chunks (handles 600MB+ without loading into RAM)
        bytes_written = await stream_upload_to_disk(file, tmp_file_path)
        print(f"🎤 Received {bytes_written/1024/1024:.1f} MB from {user.username}: {file.filename}")

        # Validate WAV by opening the file header (cheap — no full load)
        try:
            with wave.open(tmp_file_path, 'rb') as _:
                pass
        except Exception:
            try: os.remove(tmp_file_path)
            except: pass
            raise HTTPException(status_code=400, detail="Only WAV files supported")

        print(f"🎤 Transcribing for {user.username}: {file.filename}")
        result        = _transcribe_file(tmp_file_path)
        transcription = result.get("text", "").strip()
        language      = result.get("language", "unknown")
        duration      = _get_duration(tmp_file_path)

        print(f"✓ Transcription complete: {len(transcription)} characters")

        new_tr = Transcription(
            user_id=user.id, username=user.username,
            filename=file.filename, transcription_text=transcription,
            language=language, duration=duration,
        )
        db.add(new_tr)
        db.commit()
        db.refresh(new_tr)

        print(f"✓ Saved to database (ID: {new_tr.id})")
        asyncio.create_task(cleanup_file_delayed(tmp_file_path, delay=30))

        return JSONResponse(content={
            "text":             transcription,
            "filename":         file.filename,
            "language":         language,
            "duration":         duration,
            "user":             user.username,
            "transcription_id": new_tr.id,
            "can_summarize":    len(transcription) >= 10,
        })

    except HTTPException:
        if tmp_file_path and os.path.exists(tmp_file_path):
            os.remove(tmp_file_path)
        raise
    except Exception as e:
        if tmp_file_path:
            try: os.remove(tmp_file_path)
            except: pass
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")


# ---- Generate Quiz ----

@app.post("/api/generate-quiz")
async def generate_quiz(
    request:          Request,
    text:             str = Form(...),
    source:           str = Form("transcription"),
    num_questions:    int = Form(5),
    difficulty:       str = Form("hard"),
    question_type:    str = Form("all"),
    transcription_id: int = Form(None),
    db: Session = Depends(get_db),
):
    """Generate mixed-format quiz via Claude"""
    user = await get_current_user(request, db)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")

    try:
        if not text or len(text.strip()) < 50:
            raise HTTPException(status_code=400, detail="Text too short for quiz")
        if not 1 <= num_questions <= 10:
            raise HTTPException(status_code=400, detail="Questions must be 1–10")
        if difficulty not in ("easy", "medium", "hard"):
            raise HTTPException(status_code=400, detail="Invalid difficulty")

        print(f"🎯 Generating {num_questions} {difficulty} {question_type} quiz for {user.username}...")
        loop      = asyncio.get_event_loop()
        quiz_data = await loop.run_in_executor(
            None, generate_quiz_with_claude, text, num_questions, difficulty, question_type
        )
        print(f"✓ Quiz generated: {quiz_data['total']} questions")

        if transcription_id:
            tr = db.query(Transcription).filter(
                Transcription.id      == transcription_id,
                Transcription.user_id == user.id,
            ).first()
            if tr:
                tr.quiz_json = json.dumps(quiz_data)
                db.commit()
                print("✓ Quiz saved to database")

        return JSONResponse(content={
            "quiz":          quiz_data,
            "source":        source,
            "num_questions": quiz_data['total'],
            "difficulty":    difficulty,
        })

    except HTTPException:
        raise
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Quiz generation failed: {str(e)}")


# ---- Auto Transcribe + Quiz ----

@app.post("/api/auto-transcribe-quiz")
async def auto_transcribe_quiz(
    request:       Request,
    file:          UploadFile = File(...),
    num_questions: int        = Form(5),
    difficulty:    str        = Form("medium"),
    question_type: str        = Form("all"),
    db: Session = Depends(get_db),
):
    """Auto transcribe audio and generate quiz immediately"""
    user = await get_current_user(request, db)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")

    tmp_file_path = None
    import time

    try:
        timestamp     = datetime.now().strftime("%Y%m%d_%H%M%S")
        tmp_file_path = os.path.join(tempfile.gettempdir(), f"auto_{user.username}_{timestamp}.wav")

        bytes_written = await stream_upload_to_disk(file, tmp_file_path)
        print(f"🎤 Received {bytes_written/1024/1024:.1f} MB for auto-pipeline ({user.username})")

        try:
            with wave.open(tmp_file_path, 'rb') as _:
                pass
        except Exception:
            try: os.remove(tmp_file_path)
            except: pass
            raise HTTPException(status_code=400, detail="Only WAV files supported")

        print(f"🎤 Auto-transcribing for {user.username}...")
        t0 = time.time()
        result        = _transcribe_file(tmp_file_path)
        t1 = time.time()
        print(f"  ⏱ Whisper transcription: {t1-t0:.2f}s")
        transcription = result.get("text", "").strip()
        language      = result.get("language", "unknown")
        duration      = _get_duration(tmp_file_path)

        print(f"✓ Transcription: {len(transcription)} characters")

        # Run summary + quiz CONCURRENTLY for maximum speed
        print("📝 Parallel: summary + quiz via Claude...")
        t_start      = time.time()
        loop         = asyncio.get_event_loop()
        summary_fut  = loop.run_in_executor(None, generate_summary, transcription)
        quiz_fut     = loop.run_in_executor(
            None, generate_quiz_with_claude, transcription, num_questions, difficulty, question_type
        )
        summary, quiz_data = await asyncio.gather(summary_fut, quiz_fut)
        elapsed = time.time() - t_start
        print(f"  ⏱ Claude summary + quiz (parallel): {elapsed:.2f}s")
        print(f"  ⏱ TOTAL pipeline: {time.time()-t0:.2f}s")

        new_tr = Transcription(
            user_id=user.id, username=user.username,
            filename=file.filename, transcription_text=transcription,
            summary=summary, quiz_json=json.dumps(quiz_data),
            language=language, duration=duration,
        )
        db.add(new_tr)
        db.commit()
        db.refresh(new_tr)

        print(f"✓ Saved to database (ID: {new_tr.id})")
        asyncio.create_task(cleanup_file_delayed(tmp_file_path, delay=30))

        return JSONResponse(content={
            "success":          True,
            "transcription":    transcription,
            "summary":          summary,
            "quiz":             quiz_data,
            "transcription_id": new_tr.id,
            "language":         language,
            "duration":         duration,
            "processing_time":  round(elapsed, 2),
        })

    except Exception as e:
        if tmp_file_path:
            try: os.remove(tmp_file_path)
            except: pass
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Auto transcription failed: {str(e)}")


# ---- Upload + Transcribe + Quiz ----

@app.post("/api/upload-transcribe-quiz")
async def upload_transcribe_quiz(
    request:       Request,
    file:          UploadFile = File(...),
    num_questions: int        = Form(5),
    difficulty:    str        = Form("medium"),
    question_type: str        = Form("all"),
    db: Session = Depends(get_db),
):
    """Upload file, transcribe and generate quiz immediately"""
    user = await get_current_user(request, db)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")

    tmp_file_path = None
    import time

    try:
        timestamp     = datetime.now().strftime("%Y%m%d_%H%M%S")
        tmp_file_path = os.path.join(tempfile.gettempdir(), f"upload_{user.username}_{timestamp}.wav")

        bytes_written = await stream_upload_to_disk(file, tmp_file_path)
        print(f"🎤 Received {bytes_written/1024/1024:.1f} MB upload from {user.username}: {file.filename}")

        try:
            with wave.open(tmp_file_path, 'rb') as _:
                pass
        except Exception:
            try: os.remove(tmp_file_path)
            except: pass
            raise HTTPException(status_code=400, detail="Only WAV files supported")

        print(f"🎤 Processing upload for {user.username}: {file.filename}")
        t0 = time.time()
        result        = _transcribe_file(tmp_file_path)
        t1 = time.time()
        print(f"  ⏱ Whisper transcription: {t1-t0:.2f}s")
        transcription = result.get("text", "").strip()
        language      = result.get("language", "unknown")
        duration      = _get_duration(tmp_file_path)

        print(f"✓ Transcription: {len(transcription)} characters")

        print("📝 Parallel: summary + quiz via Claude...")
        t_start     = time.time()
        loop        = asyncio.get_event_loop()
        summary_fut = loop.run_in_executor(None, generate_summary, transcription)
        quiz_fut    = loop.run_in_executor(
            None, generate_quiz_with_claude, transcription, num_questions, difficulty, question_type
        )
        summary, quiz_data = await asyncio.gather(summary_fut, quiz_fut)
        elapsed = time.time() - t_start
        print(f"  ⏱ Claude summary + quiz (parallel): {elapsed:.2f}s")
        print(f"  ⏱ TOTAL pipeline: {time.time()-t0:.2f}s")

        new_tr = Transcription(
            user_id=user.id, username=user.username,
            filename=file.filename, transcription_text=transcription,
            summary=summary, quiz_json=json.dumps(quiz_data),
            language=language, duration=duration,
        )
        db.add(new_tr)
        db.commit()
        db.refresh(new_tr)

        print(f"✓ Saved to database (ID: {new_tr.id})")
        asyncio.create_task(cleanup_file_delayed(tmp_file_path, delay=30))

        return JSONResponse(content={
            "success":          True,
            "transcription":    transcription,
            "summary":          summary,
            "quiz":             quiz_data,
            "transcription_id": new_tr.id,
            "language":         language,
            "duration":         duration,
            "filename":         file.filename,
            "processing_time":  round(elapsed, 2),
        })

    except HTTPException:
        if tmp_file_path and os.path.exists(tmp_file_path):
            os.remove(tmp_file_path)
        raise
    except Exception as e:
        if tmp_file_path:
            try: os.remove(tmp_file_path)
            except: pass
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")


# ---- Chat ----

@app.post("/api/chat")
async def chat_with_audio(
    request: Request,
    body:    ChatRequest,
    db: Session = Depends(get_db),
):
    """
    Answer a user question grounded in the audio transcription + summary.
    Frontend sends: message, transcription, summary, history.
    """
    user = await get_current_user(request, db)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")

    try:
        if not body.message or not body.message.strip():
            raise HTTPException(status_code=400, detail="Message cannot be empty")
        if not body.transcription or len(body.transcription.strip()) < 5:
            raise HTTPException(status_code=400, detail="No transcription context provided")

        print(f"💬 Chat from {user.username}: {body.message[:80]}...")
        history_dicts = [{"role": m.role, "content": m.content} for m in (body.history or [])]

        loop  = asyncio.get_event_loop()
        reply = await loop.run_in_executor(
            None,
            answer_question_from_context,
            body.message,
            body.transcription,
            body.summary or "",
            history_dicts,
        )

        print(f"✓ Chat reply generated ({len(reply)} chars)")
        return JSONResponse(content={"reply": reply, "user": user.username})

    except HTTPException:
        raise
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")


# ---- Health ----

@app.get("/health")
async def health_check(db: Session = Depends(get_db)):
    """Health check endpoint"""
    try:
        user_count = db.query(User).count()
        tr_count   = db.query(Transcription).count()
        return {
            "status":                 "healthy",
            "database":               "postgresql",
            "database_name":          DATABASE_CONFIG['NAME'],
            "database_host":          DATABASE_CONFIG['HOST'],
            "transcription_model":    f"whisper-{WHISPER_MODEL_SIZE}",
            "summary_pipeline":       (
                [f"hf-chat-analytical:{m}" for m in HF_SUMMARY_CHAT_MODELS] if hf_client else ["hf:disabled"]
            ) + [
                f"claude:{CLAUDE_MODEL}",
                f"hf-bart:{HF_SUMMARY_MODEL}" if hf_client else "hf-bart:disabled",
                "local-extractive",
            ],
            "summary_active_model":   _HF_SUMMARY_MODEL_CACHE or "(none yet — no summary served this session)",
            "quiz_pipeline":          [f"hf:{HF_CHAT_MODEL}" if hf_client else "hf:disabled",
                                       f"claude:{CLAUDE_MODEL}", "local-generator"],
            "chat_pipeline":          [f"hf:{HF_CHAT_MODEL}" if hf_client else "hf:disabled",
                                       f"claude:{CLAUDE_MODEL}", "local-intent-router"],
            "hf_enabled":             bool(hf_client),
            "claude_enabled":         bool(os.environ.get("ANTHROPIC_API_KEY")),
            "quiz_available":         True,
            "quiz_types":             ["MCQ", "True/False", "Fill in the Blank"],
            "chat_available":         True,
            "version":                "11.0.0-HF+CLAUDE-TIERED",
            "features": [
                "authentication", "registration", "transcription",
                "hf-summarization", "claude-summarization",
                "hf-quiz-generation", "claude-quiz-generation",
                "hf-chat", "claude-chat",
                "local-quiz-fallback", "local-chat-fallback",
                "postgresql", "parallel-processing", "tts-speaker-button",
            ],
            "users_count":            user_count,
            "transcriptions_count":   tr_count,
        }
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


# ---- Startup / Shutdown ----

@app.on_event("startup")
async def startup_event():
    hf_state     = f"ENABLED ({HF_CHAT_MODEL})" if hf_client else "disabled (set HF_TOKEN)"
    claude_state = "ENABLED" if os.environ.get("ANTHROPIC_API_KEY") else "disabled (set ANTHROPIC_API_KEY)"
    print("=" * 70)
    print("🎙️  AUDIO2QUIZ — HF + Claude Tiered Edition v11.0")
    print("=" * 70)
    print("✓ Framework       : FastAPI")
    print("✓ Database        : PostgreSQL")
    print(f"✓ DB              : {DATABASE_CONFIG['NAME']} @ {DATABASE_CONFIG['HOST']}:{DATABASE_CONFIG['PORT']}")
    asr_engine = "faster-whisper (int8)" if HAS_FASTER_WHISPER else "openai-whisper"
    print(f"✓ Transcription   : {asr_engine} '{WHISPER_MODEL_SIZE}'")
    print(f"✓ Long-audio mode : chunk every {WHISPER_CHUNK_SECONDS}s × {WHISPER_MAX_PARALLEL} workers parallel")
    print(f"✓ Long-text mode  : map-reduce summary + sampled quiz (>{LONG_TEXT_THRESHOLD} chars)")
    print(f"✓ HF Inference    : {hf_state}")
    print(f"✓ Claude          : {claude_state}")
    print(f"✓ Summary models  : best-first chain ({len(HF_SUMMARY_CHAT_MODELS)} models)")
    for i, _m in enumerate(HF_SUMMARY_CHAT_MODELS, 1):
        print(f"      {i}. {_m}")
    print(f"  (Claude → HF BART-CNN → extractive used as final fallbacks)")
    print(f"✓ Quiz tiers      : HF {HF_CHAT_MODEL} → Claude → local")
    print(f"✓ Chat tiers      : HF {HF_CHAT_MODEL} → Claude → local")
    print("✓ Quiz Types      : MCQ | True/False | Fill in the Blank")
    print("✓ Speed           : Summary + Quiz run in parallel")
    print("=" * 70)


@app.on_event("shutdown")
async def shutdown_event():
    print("\n✓ Shutting down gracefully...")
    temp_dir = tempfile.gettempdir()
    try:
        for fname in os.listdir(temp_dir):
            if fname.startswith(("audio_", "auto_", "upload_")) and fname.endswith(".wav"):
                try:
                    os.remove(os.path.join(temp_dir, fname))
                except Exception:
                    pass
    except Exception:
        pass


if __name__ == "__main__":
    import uvicorn
    print("\n🚀 Starting AUDIO2QUIZ (Claude Edition)...")
    print("🔐 PostgreSQL Authentication Enabled")
    print("📝 Claude-Powered Summarization")
    print("🎯 Mixed Format Quiz Generation:")
    print("   ✓ Multiple Choice Questions")
    print("   ✓ True/False Questions")
    print("   ✓ Fill in the Blank Questions")
    print("💬 Audio Chat Assistant: Claude-Powered (grounded Q&A)")
    print("📱 Open http://localhost:8000 in your browser\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)