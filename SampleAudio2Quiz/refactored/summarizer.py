import re
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

from huggingface_hub.errors import HfHubHTTPError

from config import (
    claude_client, CLAUDE_MODEL,
    hf_client, HF_SUMMARY_MODEL, HF_SUMMARY_CHAT_MODELS,
    LONG_TEXT_THRESHOLD,
    WORDS_PER_MINUTE, SUMMARY_LINES_PER_MIN,
    SUMMARY_MIN_LINES, SUMMARY_MAX_LINES,
)

# Cache of the first model in the chain that's actually working this session
_HF_SUMMARY_MODEL_CACHE: Optional[str] = None


#  HF Low-Level Helpers 

def _hf_summarize(text: str, max_length: int = 160, min_length: int = 50) -> Optional[str]:
    """Summarize via HF BART-CNN. Returns None on any failure."""
    if not hf_client:
        return None
    try:
        snippet = text[:3500]
        result  = hf_client.summarization(
            snippet,
            model=HF_SUMMARY_MODEL,
            parameters={"max_length": max_length, "min_length": min_length, "do_sample": False},
        )
        out = getattr(result, "summary_text", None)
        if not out and isinstance(result, dict):
            out = result.get("summary_text")
        if not out and isinstance(result, list) and result:
            first = result[0]
            out   = getattr(first, "summary_text", None) or (first.get("summary_text") if isinstance(first, dict) else None)
        return out.strip() if out else None
    except HfHubHTTPError as e:
        print(f"HF summary HTTP error: {e}")
    except Exception as e:
        print(f"HF summary error: {e}")
    return None


def _hf_chat(system: str, user: str, history: Optional[list] = None,
             max_tokens: int = 600, temperature: float = 0.4,
             model: Optional[str] = None) -> Optional[str]:
    """Chat completion via HF Inference API (OpenAI-compatible). Returns text or None."""
    if not hf_client:
        return None
    chosen_model = model or "Qwen/Qwen2.5-7B-Instruct"
    try:
        msgs: list = [{"role": "system", "content": system}]
        if history:
            for turn in history:
                role    = turn.get("role")
                content = (turn.get("content") or "").strip()
                if role in ("user", "assistant") and content:
                    msgs.append({"role": role, "content": content})
        msgs.append({"role": "user", "content": user})

        result  = hf_client.chat_completion(
            messages=msgs, model=chosen_model,
            max_tokens=max_tokens, temperature=temperature,
        )
        choices = getattr(result, "choices", None) or (result.get("choices") if isinstance(result, dict) else None)
        if choices:
            first   = choices[0]
            msg     = getattr(first, "message", None) or (first.get("message") if isinstance(first, dict) else None)
            if msg is not None:
                content = getattr(msg, "content", None) or (msg.get("content") if isinstance(msg, dict) else None)
                if content:
                    return content.strip()
    except HfHubHTTPError as e:
        print(f"HF chat HTTP error ({chosen_model}): {e}")
    except Exception as e:
        print(f"HF chat error ({chosen_model}): {e}")
    return None


#  Prompt Builders 

def _summary_target_lines(text: str) -> int:
    """Pick a target summary length from the transcript size."""
    words   = len((text or "").split())
    minutes = words / WORDS_PER_MINUTE if WORDS_PER_MINUTE else 0
    target  = round(minutes * SUMMARY_LINES_PER_MIN)
    return max(SUMMARY_MIN_LINES, min(SUMMARY_MAX_LINES, target))


def build_comprehensive_summary_system(target_lines: int) -> str:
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


# Per-chunk (map step) prompt
CHUNK_SUMMARY_SYSTEM = (
    "You are a careful note-taker. Summarize the following passage from a longer "
    "audio transcript. Capture every distinct point, fact, name, number, and example "
    "that appears in this passage — but ONLY what is actually in this passage. "
    "Output 4 to 8 sentences in plain prose. No headers, no bullets, no preface like "
    "\"This passage discusses\". Start directly with the first sentence of the summary."
)


#  Output Cleaning 

def _clean_summary_output(text: str) -> str:
    """Strip only clear meta-preamble patterns and stray markdown the prompt forbade."""
    if not text:
        return ""
    out = text.strip()

    out = re.sub(r'^```(?:\w+)?\s*\n', '', out)
    out = re.sub(r'\n\s*```\s*$', '', out).strip()

    preface_patterns = [
        r"^here(?:'s| is)?\s+(?:a\s+)?(?:\w+\s+){0,4}summary(?:[^:\n]{0,80})?:\s*\n+",
        r"^summary\s*[:\-–]\s*\n+",
        r"^summary\s*\n+",
        r"^#{1,6}\s+[^\n]+\n+",
        r"^\*{1,3}[^*\n]+\*{1,3}\s*\n\n+",
    ]
    for _ in range(3):
        before = out
        for p in preface_patterns:
            out = re.sub(p, "", out, count=1, flags=re.IGNORECASE).strip()
        if out == before:
            break

    out = re.sub(r'^[•\-\*]\s+', '', out, flags=re.MULTILINE)
    out = re.sub(r'\n{3,}', '\n\n', out).strip()
    return out


#  Tier Implementations 

def _claude_summarize(text: str, system_prompt: str, max_tokens: int) -> Optional[str]:
    if not __import__('os').environ.get("ANTHROPIC_API_KEY"):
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
    """Walk HF_SUMMARY_CHAT_MODELS chain; cache the first working model."""
    global _HF_SUMMARY_MODEL_CACHE
    if not hf_client or not HF_SUMMARY_CHAT_MODELS:
        return None

    user_msg = f"Audio transcript to analyze and summarize:\n\n{text[:12000]}"

    if _HF_SUMMARY_MODEL_CACHE:
        cleaned = _try_summary_model(_HF_SUMMARY_MODEL_CACHE, system_prompt, user_msg, max_tokens, min_chars)
        if cleaned:
            print(f"  ✓ analytical summary via {_HF_SUMMARY_MODEL_CACHE}")
            return cleaned
        print(f"  ⚠ cached summary model failed ({_HF_SUMMARY_MODEL_CACHE}); re-walking chain")
        _HF_SUMMARY_MODEL_CACHE = None

    for model in HF_SUMMARY_CHAT_MODELS:
        cleaned = _try_summary_model(model, system_prompt, user_msg, max_tokens, min_chars)
        if cleaned:
            _HF_SUMMARY_MODEL_CACHE = model
            print(f"  ✓ analytical summary via {model} (chain position {HF_SUMMARY_CHAT_MODELS.index(model) + 1}/{len(HF_SUMMARY_CHAT_MODELS)})")
            return cleaned

    return None


def _extractive_summary_fallback(text: str, target_sentences: int = 8) -> str:
    """
    Score sentences by keyword density and return the top N in their original order.
    Used only when both Claude and HF tiers are unavailable.
    """
    stop = {
        "the","a","an","and","or","but","is","are","was","were","be","been","being",
        "of","to","in","on","at","for","with","by","from","as","that","this","it","its",
        "i","you","he","she","we","they","them","us","my","your","our","their","his","her",
        "so","if","do","does","did","have","has","had","will","would","can","could","should",
        "may","might","what","who","when","where","why","how","not","no","yes","just","also",
        "than","then","there","very","really","like","because","about","into","over","under",
    }

    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text.strip()) if len(s.strip()) >= 15]
    if not sentences:
        return text[:1500].strip()
    if len(sentences) <= target_sentences:
        return " ".join(sentences)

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
    top    = sorted(scored[:target_sentences], key=lambda x: x[1])
    chosen = [s for _, _, s in top]

    if len(chosen) >= 6:
        third = max(2, len(chosen) // 3)
        paragraphs = [
            " ".join(chosen[:third]),
            " ".join(chosen[third:third * 2]),
            " ".join(chosen[third * 2:]),
        ]
        return "\n\n".join(p for p in paragraphs if p)
    return " ".join(chosen)


#  One-Pass + Chunked Helpers 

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


def _summary_one_pass(text: str, *, comprehensive: bool, target_lines: int = 8) -> str:
    """
    Run a single summarization pass through the tiers.
    comprehensive=True  → analytical summary ≈ target_lines lines (final summary).
    comprehensive=False → 4-8 sentence chunk summary (map step).
    Tier order: Claude → HF chat → BART → extractive.
    """
    if comprehensive:
        system_prompt = build_comprehensive_summary_system(target_lines)
        max_tokens    = min(900, int(target_lines * 35) + 150)
        min_chars     = max(120, target_lines * 20)

        out = _claude_summarize(text[:14000], system_prompt, max_tokens=max_tokens)
        if out and len(out) >= min_chars:
            print(f"  ✓ analytical summary via Claude (~{target_lines} lines, {len(out)} chars)")
            return out

        out = _hf_chat_summarize(text, system_prompt, max_tokens=max_tokens, min_chars=min_chars)
        if out and len(out) >= min_chars:
            return out

        bart_max = min(400, int(target_lines * 28) + 60)
        bart_min = max(40, int(target_lines * 12))
        hf_bart  = _hf_summarize(text, max_length=bart_max, min_length=bart_min)
        if hf_bart:
            print(f"  ⚠ summary fell back to BART-CNN (will be shorter, less analytical)")
            return _clean_summary_output(hf_bart)

        print("  ⚠ summary fell back to local extractive ranking")
        return _extractive_summary_fallback(text, target_sentences=target_lines)

    # Map step (per-chunk)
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


#  Public Entry Point 

def generate_summary(text: str, max_length: int = 120, min_length: int = 40) -> str:
    """
    Generate a comprehensive summary of the audio transcription.
    Short text  → one comprehensive pass (Claude → HF chat → BART → extractive).
    Long text   → map-reduce over chunks, then one comprehensive reduce step.
    """
    text = (text or "").strip()
    if len(text) < 30:
        return text or "Audio is too short to summarize."

    target_lines = _summary_target_lines(text)
    print(f"📐 Summary target: ~{target_lines} lines for {len(text.split())} words")

    if len(text) <= LONG_TEXT_THRESHOLD:
        out = _summary_one_pass(text, comprehensive=True, target_lines=target_lines)
        print(f"✓ Comprehensive summary generated ({len(out)} chars, single pass)")
        return out

    chunks = _split_text_into_chunks(text, chunk_chars=4000)
    print(f"📝 Long transcript ({len(text)} chars) → map-reduce over {len(chunks)} chunks")

    with ThreadPoolExecutor(max_workers=min(4, len(chunks))) as ex:
        chunk_summaries = list(ex.map(
            lambda c: _summary_one_pass(c, comprehensive=False),
            chunks,
        ))

    combined = "\n\n".join(s for s in chunk_summaries if s).strip()

    while len(combined) > 14000:
        mid   = len(combined) // 2
        cut   = combined.rfind("\n\n", 0, mid + 500) or mid
        left  = _summary_one_pass(combined[:cut], comprehensive=False)
        right = _summary_one_pass(combined[cut:], comprehensive=False)
        combined = (left + "\n\n" + right).strip()

    final = _summary_one_pass(combined, comprehensive=True, target_lines=target_lines)
    print(f"✓ Comprehensive summary generated ({len(final)} chars, map-reduce over {len(chunks)} chunks)")
    return final