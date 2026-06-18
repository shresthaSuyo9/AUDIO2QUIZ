import asyncio
import json
import os
import tempfile
import wave
from datetime import datetime
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from sqlalchemy.orm import Session
from typing import List, Optional

# ---- Internal modules ----
from config import (
    HF_CHAT_MODEL, HF_SUMMARY_CHAT_MODELS, HF_SUMMARY_MODEL,
    LONG_TEXT_THRESHOLD, WHISPER_CHUNK_SECONDS, WHISPER_MAX_PARALLEL,
    WHISPER_MODEL_SIZE, hf_client, CLAUDE_MODEL,
    ACCESS_TOKEN_EXPIRE_MINUTES, DATABASE_CONFIG,
)
from database import User, Transcription, get_db
from auth import (
    hash_password, verify_password,
    create_access_token, get_current_user,
)
from transcription import (
    HAS_FASTER_WHISPER,
    _transcribe_file, _get_duration,
    stream_upload_to_disk, cleanup_file_delayed,
)
from summarizer import generate_summary, _HF_SUMMARY_MODEL_CACHE
from quiz import generate_quiz_with_claude
from chat import answer_question_from_context


#  App Setup 

app = FastAPI(title="Audio Transcription Service")

os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")


#  Pydantic Models 

class ChatMessage(BaseModel):
    role:    str
    content: str


class ChatRequest(BaseModel):
    message:       str
    transcription: str
    summary:       Optional[str]               = ""
    history:       Optional[List[ChatMessage]] = []


#  Page Routes

@app.get("/")
async def root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/register")
async def register_page(request: Request):
    return templates.TemplateResponse("register.html", {"request": request})


@app.get("/login")
async def login_page(request: Request, db: Session = Depends(get_db)):
    user = await get_current_user(request, db)
    if user:
        return RedirectResponse(url="/dashboard", status_code=302)
    return templates.TemplateResponse("login.html", {"request": request})


@app.get("/dashboard")
async def dashboard(request: Request, db: Session = Depends(get_db)):
    user = await get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    return templates.TemplateResponse("dashboard.html", {"request": request, "username": user.username})


#  Auth API

@app.post("/api/register")
async def register(
    username: str = Form(...),
    email:    str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db),
):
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
    response = JSONResponse(content={"message": "Logout successful"})
    response.delete_cookie("access_token")
    return response


@app.get("/api/me")
async def get_me(request: Request, db: Session = Depends(get_db)):
    user = await get_current_user(request, db)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return {
        "id":         user.id,
        "username":   user.username,
        "email":      user.email,
        "created_at": user.created_at.isoformat(),
    }


#  Summarize

@app.post("/api/summarize")
async def summarize_text(
    request:          Request,
    text:             str = Form(...),
    transcription_id: int = Form(None),
    db: Session = Depends(get_db),
):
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


#  Transcribe

@app.post("/transcribe")
async def transcribe_audio(
    request: Request,
    file:    UploadFile = File(...),
    db: Session = Depends(get_db),
):
    user = await get_current_user(request, db)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")

    tmp_file_path = None
    try:
        timestamp     = datetime.now().strftime("%Y%m%d_%H%M%S")
        tmp_file_path = os.path.join(tempfile.gettempdir(), f"audio_{user.username}_{timestamp}.wav")

        bytes_written = await stream_upload_to_disk(file, tmp_file_path)
        print(f"🎤 Received {bytes_written/1024/1024:.1f} MB from {user.username}: {file.filename}")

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


#  Generate Quiz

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


#  Auto Transcribe + Quiz

@app.post("/api/auto-transcribe-quiz")
async def auto_transcribe_quiz(
    request:       Request,
    file:          UploadFile = File(...),
    num_questions: int        = Form(5),
    difficulty:    str        = Form("medium"),
    question_type: str        = Form("all"),
    db: Session = Depends(get_db),
):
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
        t0            = time.time()
        result        = _transcribe_file(tmp_file_path)
        t1            = time.time()
        print(f"  ⏱ Whisper transcription: {t1-t0:.2f}s")
        transcription = result.get("text", "").strip()
        language      = result.get("language", "unknown")
        duration      = _get_duration(tmp_file_path)

        print(f"✓ Transcription: {len(transcription)} characters")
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


#  Upload + Transcribe + Quiz

@app.post("/api/upload-transcribe-quiz")
async def upload_transcribe_quiz(
    request:       Request,
    file:          UploadFile = File(...),
    num_questions: int        = Form(5),
    difficulty:    str        = Form("medium"),
    question_type: str        = Form("all"),
    db: Session = Depends(get_db),
):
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
        t0            = time.time()
        result        = _transcribe_file(tmp_file_path)
        t1            = time.time()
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


#  Chat

@app.post("/api/chat")
async def chat_with_audio(
    request: Request,
    body:    ChatRequest,
    db: Session = Depends(get_db),
):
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
            None, answer_question_from_context,
            body.message, body.transcription, body.summary or "", history_dicts,
        )

        print(f"✓ Chat reply generated ({len(reply)} chars)")
        return JSONResponse(content={"reply": reply, "user": user.username})

    except HTTPException:
        raise
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")


#  Health

@app.get("/health")
async def health_check(db: Session = Depends(get_db)):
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
            "users_count":          user_count,
            "transcriptions_count": tr_count,
        }
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


#  Startup / Shutdown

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
                try:    os.remove(os.path.join(temp_dir, fname))
                except: pass
    except Exception:
        pass


#  Entry point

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