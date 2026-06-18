import asyncio
import os
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import UploadFile

try:
    from faster_whisper import WhisperModel
    HAS_FASTER_WHISPER = True
except ImportError:
    HAS_FASTER_WHISPER = False

import whisper  # kept for raw WAV fallback path

from config import (
    WHISPER_MODEL_SIZE, WHISPER_CPU_THREADS,
    WHISPER_MAX_PARALLEL, WHISPER_CHUNK_SECONDS,
)


#  Model Loading 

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


#  WAV Helpers 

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
    the entire file into memory. Returns total bytes written.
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


def _get_duration(file_path: str) -> Optional[int]:
    try:
        with wave.open(file_path, 'rb') as wf:
            return int(wf.getnframes() / wf.getframerate())
    except Exception:
        return None


#  Chunking 

def _split_wav_into_chunks(wav_path: str, chunk_seconds: int) -> List[str]:
    """
    Split a WAV file into ~chunk_seconds parts using only the stdlib `wave`
    module. Returns a list of chunk file paths.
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


#  Transcription Core 

def _fw_transcribe_chunk(audio_path: str, language: Optional[str] = None) -> tuple:
    """Single-chunk transcribe with faster-whisper. Returns (text, language)."""
    segments, info = fw_model.transcribe(
        audio_path,
        beam_size=1,
        best_of=1,
        temperature=0,
        condition_on_previous_text=False,
        without_timestamps=True,
        vad_filter=True,
        language=language,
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
      - faster-whisper preferred (4× faster via int8)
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

    # Detect language on first chunk only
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