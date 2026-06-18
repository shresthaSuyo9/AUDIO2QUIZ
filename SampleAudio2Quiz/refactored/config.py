import os
import secrets
from typing import Optional
import anthropic
from huggingface_hub import InferenceClient


#  Local secrets loader 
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


#  Claude API Client 
claude_client = anthropic.Anthropic(
    api_key=os.environ.get("ANTHROPIC_API_KEY", "")
)
CLAUDE_MODEL = "claude-sonnet-4-5"


#  Hugging Face Inference Client 
HF_TOKEN              = os.environ.get("HF_TOKEN", "")
HF_SUMMARY_MODEL      = os.environ.get("HF_SUMMARY_MODEL", "facebook/bart-large-cnn")
HF_CHAT_MODEL         = os.environ.get("HF_CHAT_MODEL", "Qwen/Qwen2.5-7B-Instruct")

_DEFAULT_SUMMARY_MODEL_CHAIN = (
    "Qwen/Qwen2.5-7B-Instruct,"
    "Qwen/Qwen2.5-72B-Instruct,"
    "meta-llama/Llama-3.1-8B-Instruct,"
    "meta-llama/Llama-3.3-70B-Instruct"
)
HF_SUMMARY_CHAT_MODELS = [
    m.strip() for m in os.environ.get(
        "HF_SUMMARY_CHAT_MODELS",
        os.environ.get("HF_SUMMARY_CHAT_MODEL", _DEFAULT_SUMMARY_MODEL_CHAIN),
    ).split(",")
    if m.strip()
]

hf_client: Optional[InferenceClient] = InferenceClient(token=HF_TOKEN) if HF_TOKEN else None


#  Security 
SECRET_KEY = secrets.token_urlsafe(32)
ALGORITHM  = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60


#  PostgreSQL Database 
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


#  Whisper 
WHISPER_MODEL_SIZE    = os.environ.get("WHISPER_MODEL",         "tiny")
WHISPER_CPU_THREADS   = int(os.environ.get("WHISPER_CPU_THREADS",  "2"))
WHISPER_MAX_PARALLEL  = int(os.environ.get("WHISPER_MAX_PARALLEL", "4"))
WHISPER_CHUNK_SECONDS = int(os.environ.get("WHISPER_CHUNK_SECONDS","60"))


#  Summary tuning 
LONG_TEXT_THRESHOLD   = int(os.environ.get("LONG_TEXT_THRESHOLD",  "12000"))
WORDS_PER_MINUTE      = float(os.environ.get("SUMMARY_WORDS_PER_MIN", "150"))
SUMMARY_LINES_PER_MIN = float(os.environ.get("SUMMARY_LINES_PER_MIN", "3"))
SUMMARY_MIN_LINES     = int(os.environ.get("SUMMARY_MIN_LINES",    "5"))
SUMMARY_MAX_LINES     = int(os.environ.get("SUMMARY_MAX_LINES",    "20"))


#  Quiz tuning 
QUIZ_QUESTIONS_PER_MIN = float(os.environ.get("QUIZ_QUESTIONS_PER_MIN", "2"))
QUIZ_MIN_QUESTIONS     = int(os.environ.get("QUIZ_MIN_QUESTIONS",       "3"))