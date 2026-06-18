import re
from typing import List, Optional

from config import claude_client, CLAUDE_MODEL, hf_client, HF_CHAT_MODEL
from summarizer import _hf_chat   # reuse the same HF chat helper


#  Stopwords 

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

QUIZ_STOPWORDS = {
    "the","a","an","and","or","but","is","are","was","were","be","been","being",
    "of","to","in","on","at","for","with","by","from","as","that","this","it","its",
}


#  System Prompt 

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


#  Local Utility Helpers 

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


#  Local Intent-Routed Fallback 

def _local_chat_fallback(question: str, transcription: str, summary: str) -> str:
    """
    Intent-routed local fallback. Different question intents produce different
    structured answers so two distinct questions never return the same text.
    """
    q_lower   = question.lower().strip()
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', transcription) if len(s.strip()) >= 15]

    # Intent 1: explicit summary
    if any(t in q_lower for t in ["summarize", "summary", "overview", "gist", "brief", "tl;dr"]):
        body = summary.strip() if summary and len(summary.strip()) > 20 \
            else " ".join(_rank_sentences_by_keyword_density(sentences, 3)) or " ".join(sentences[:3])
        return f"**Summary of the audio**\n\n{body}"

    # Intent 2: main topics
    if any(t in q_lower for t in ["main topic", "topics covered", "what topics", "what does the audio cover",
                                  "what is covered", "what covers", "subject", "subjects",
                                  "what is this about", "what's this about"]):
        topics = _extract_topic_terms(sentences, 6)
        if topics:
            return "**Main topics covered**\n\n" + "\n".join(f"- **{t}**" for t in topics)
        return "**Main topics covered**\n\n- The audio is too short to extract distinct topics."

    # Intent 3: key points
    if any(t in q_lower for t in ["key point", "key points", "main point", "main points",
                                  "explain", "in simple", "simply", "highlight", "highlights",
                                  "takeaway", "takeaways"]):
        top   = _rank_sentences_by_keyword_density(sentences, 5)
        lines = [f"- {s}" for s in top]
        return "**Key points (in plain language)**\n\n" + ("\n".join(lines) or "- No clear points detected.")

    # Intent 4: exam / study
    if any(t in q_lower for t in ["most important", "important for", "exam", "test", "study",
                                  "remember", "memorise", "memorize", "priority"]):
        top = _rank_sentences_by_keyword_density(sentences, 3)
        if not top:
            return "**Exam priorities**\n\n1. The audio is too short to identify exam-worthy points."
        lines = [f"{i+1}. {s}" for i, s in enumerate(top)]
        return "**Most important points to remember for an exam**\n\n" + "\n".join(lines)

    # Intent 5: definition / who is
    m = re.search(r'\b(what is|what are|define|definition of|who is|who are)\b\s+(.{2,60})', q_lower)
    if m:
        target = m.group(2).strip(" ?.")
        hits   = [s for s in sentences if target.lower() in s.lower()]
        if hits:
            return f"**About \"{target}\"**\n\n- {hits[0]}"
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


#  Public Entry Point 

def answer_question_from_context(
    question: str, transcription: str, summary: str, history: list
) -> str:
    """
    Answer a user question grounded in the audio transcription.
    Tier 1: Hugging Face chat model
    Tier 2: Claude Sonnet (with prompt-cached transcription)
    Tier 3: Local intent-routed fallback
    """
    transcription = (transcription or "").strip()
    question      = (question or "").strip()

    if len(transcription) < 5:
        return "No audio transcription is available. Please process an audio file first."
    if not question:
        return "Please type a question about the audio."

    print(f"💬 Processing chat question: {question[:80]}...")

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

    # ---------- Tier 2: Claude ----------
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

    # ---------- Tier 3: Local fallback ----------
    print("✓ Chat reply via local fallback")
    return _local_chat_fallback(question, transcription, summary)