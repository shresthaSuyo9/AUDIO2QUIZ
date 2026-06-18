import json
import random
import re
from typing import Dict, List, Optional

from huggingface_hub.errors import HfHubHTTPError

from config import (
    claude_client, CLAUDE_MODEL,
    hf_client, HF_CHAT_MODEL,
    LONG_TEXT_THRESHOLD,
    WORDS_PER_MINUTE, QUIZ_QUESTIONS_PER_MIN, QUIZ_MIN_QUESTIONS,
)
from summarizer import _hf_chat   # reuse the same HF chat helper


#  Stopwords 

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


#  Type / Count Helpers 

def _quiz_type_counts(num_questions: int, question_type: str) -> Dict[str, int]:
    """
    Decide how many of each question type to generate.
    Single type  → all questions of that type.
    "all"        → balanced mix, MCQ-weighted (~40/30/30).
    """
    if question_type in ("mcq", "true_false", "fill_blank"):
        return {question_type: num_questions}
    base = num_questions // 3
    return {
        "mcq":        num_questions - 2 * base,
        "true_false": base,
        "fill_blank": base,
    }


def _quiz_target_questions(text: str, requested: int) -> int:
    """Scale question count to recording length, never exceeding `requested`."""
    words        = len((text or "").split())
    minutes      = words / WORDS_PER_MINUTE if WORDS_PER_MINUTE else 0
    length_based = round(minutes * QUIZ_QUESTIONS_PER_MIN)
    effective    = min(requested, max(QUIZ_MIN_QUESTIONS, length_based))
    return max(1, min(effective, requested))


def _sample_diverse_segments(text: str, target_chars: int = 6000, n_segments: int = 6) -> str:
    """
    Pick `n_segments` evenly-spaced excerpts across the transcript.
    Used to keep the quiz prompt small for very long transcripts.
    """
    if len(text) <= target_chars:
        return text
    seg_len = max(400, target_chars // n_segments)
    if n_segments <= 1:
        return text[:target_chars]
    step  = max(1, (len(text) - seg_len) // (n_segments - 1))
    parts = []
    for i in range(n_segments):
        start   = min(i * step, len(text) - seg_len)
        snippet = text[start:start + seg_len]
        first_period = snippet.find(". ")
        if 0 < first_period < seg_len // 3:
            snippet = snippet[first_period + 2:]
        parts.append(snippet.strip())
    return "\n\n[…]\n\n".join(parts)


#  Prompt Builder 

def _build_quiz_prompts(text: str, num_questions: int, difficulty: str,
                        question_type: str = "all"):
    """Shared system + user prompts for both HF and Claude quiz generation."""
    difficulty_guidance = {
        "easy":   "straightforward recall; answers stated directly in the transcription",
        "medium": "requires understanding and paraphrasing — not just word-matching",
        "hard":   "requires inference, comparison, or synthesis from the transcription",
    }.get(difficulty, "requires understanding and paraphrasing")

    counts    = _quiz_type_counts(num_questions, question_type)
    label_map = {"mcq": "MCQ", "true_false": "True/False", "fill_blank": "Fill-in-the-blank"}
    dist      = ", ".join(f"exactly {n} {label_map[t]}" for t, n in counts.items() if n > 0)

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


#  JSON Parse + Validate 

def _parse_quiz_json(raw: str, num_questions: int, allowed_types: Optional[set] = None) -> list:
    """Strip fences, locate the JSON array, parse, and validate. Returns [] on failure."""
    if not raw:
        return []
    raw = re.sub(r'^```(?:json)?\s*', '', raw.strip())
    raw = re.sub(r'\s*```$', '', raw).strip()
    m   = re.search(r'\[[\s\S]*\]', raw)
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


def _validate_claude_quiz(quiz_list: list, num_questions: int,
                          allowed_types: Optional[set] = None) -> list:
    """
    Validate quiz output. Drops malformed items, normalises option labels,
    and guarantees correct_answer points to a real option.
    """
    valid_types       = allowed_types or {"mcq", "true_false", "fill_blank"}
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
                ok = False; break
            opt_text = opt.strip()
            letter   = expected_letters[j]
            body     = re.sub(r'^[A-Da-d]\s*[\)\.\:\-]\s*', '', opt_text).strip()
            if not body:
                ok = False; break
            if body.lower().replace(" ", "") in placeholder_words:
                ok = False; break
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
        label       = qtype.upper().replace("_", " ")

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


#  Public Entry Point (Tiered) 

def generate_quiz_with_claude(
    text: str, num_questions: int = 5, difficulty: str = "medium",
    question_type: str = "all",
) -> dict:
    """
    Generate a quiz grounded in the transcription.
    Tier 1: Claude Sonnet  (fast + best quality)
    Tier 2: Hugging Face chat model  (free fallback)
    Tier 3: Local enhanced generator (always works)
    """
    text = (text or "").strip()
    if len(text) < 50:
        return _build_quiz_dict([], difficulty, source="empty")

    question_type = (question_type or "all").lower().strip()
    if question_type not in ("all", "mcq", "true_false", "fill_blank"):
        question_type = "all"
    allowed_types = ({"mcq", "true_false", "fill_blank"} if question_type == "all"
                     else {question_type})

    requested     = num_questions
    num_questions = _quiz_target_questions(text, requested)
    if num_questions != requested:
        print(f"🎯 Quiz size scaled to recording: {requested} requested → {num_questions} "
              f"({len(text.split())} words)")

    if len(text) > LONG_TEXT_THRESHOLD:
        sampled     = _sample_diverse_segments(text, target_chars=6000, n_segments=max(6, num_questions))
        print(f"🎯 Long transcript ({len(text)} chars) → sampling {len(sampled)} chars across the audio")
        prompt_text = sampled
    else:
        prompt_text = text

    system_prompt, user_prompt = _build_quiz_prompts(prompt_text, num_questions, difficulty, question_type)
    quiz_tokens = min(2500, 400 + num_questions * 220)

    # Tier 1: Claude
    try:
        message   = claude_client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=quiz_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        raw       = message.content[0].text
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


#  Local Fallback 

def extract_key_facts(text: str) -> List[Dict]:
    """Extract key facts, concepts, and relationships from text"""
    raw       = [s.strip() for s in re.split(r'[.!?]+', text) if len(s.strip()) > 20]
    sentences = []
    for s in raw:
        content_words = [w for w in re.findall(r'\b[a-zA-Z]{4,}\b', s)
                         if w.lower() not in QUIZ_STOPWORDS]
        if len(content_words) >= 3:
            sentences.append(s)
    if not sentences:
        sentences = raw

    number_pattern   = r'\b\d+(?:\.\d+)?(?:\s*(?:percent|%|million|billion|thousand|years?|days?|months?))?\b'
    comparison_words = ['more', 'less', 'better', 'worse', 'higher', 'lower', 'greater', 'smaller', 'faster', 'slower']
    cause_words      = ['because', 'due to', 'leads to', 'causes', 'results in', 'therefore', 'thus', 'consequently']
    definition_words = ['is', 'are', 'was', 'were', 'refers to', 'means', 'defined as', 'known as']

    facts = []
    for sentence in sentences:
        fact = {
            'sentence': sentence, 'type': 'general',
            'key_terms': [], 'numbers': [], 'relationships': [],
        }

        numbers = re.findall(number_pattern, sentence)
        if numbers:
            fact['numbers'] = numbers
            fact['type']    = 'numerical'

        for w in definition_words:
            if f' {w} ' in sentence.lower():
                fact['type'] = 'definition'; break
        for w in cause_words:
            if w in sentence.lower():
                fact['type'] = 'cause_effect'; break
        for w in comparison_words:
            if f' {w} ' in sentence.lower():
                fact['type'] = 'comparison'; break

        seen       = set()
        tokens     = sentence.split()
        candidates: List[str] = []
        for i, raw_w in enumerate(tokens):
            w  = re.sub(r'[^a-zA-Z]', '', raw_w)
            if not w or len(w) < 5:
                continue
            wl = w.lower()
            if wl in QUIZ_STOPWORDS:
                continue
            if i == 0 and w[0].isupper() and not any(c.isupper() for c in w[1:]):
                continue
            if wl in seen:
                continue
            seen.add(wl)
            candidates.append(w)
        candidates.sort(key=lambda t: (t[0].isupper(), len(t)), reverse=True)
        fact['key_terms'] = candidates[:5]
        facts.append(fact)

    return facts


def _trim_option(s: str, limit: int = 180) -> str:
    """Keep options readable but never cut mid-word."""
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

    target_term = key_terms[0]

    if difficulty == "easy":
        question = f"What does the audio say about \"{target_term}\"?"
    elif difficulty == "medium":
        question = f"Which statement best matches what the audio says about \"{target_term}\"?"
    else:
        question = f"According to the audio, which of the following correctly describes \"{target_term}\"?"

    correct_answer = _trim_option(sentence)

    pool = []
    for other in all_facts:
        if other is fact:
            continue
        sent = other.get('sentence', '')
        if not sent or target_term.lower() in sent.lower() or sent == sentence:
            continue
        pool.append(_trim_option(sent))

    seen, distractors = set(), []
    for d in pool:
        if d in seen or d == correct_answer:
            continue
        seen.add(d); distractors.append(d)
        if len(distractors) >= 3:
            break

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
        return None

    options_raw    = [correct_answer] + distractors[:3]
    random.shuffle(options_raw)
    options        = [f"{chr(65 + i)}) {opt}" for i, opt in enumerate(options_raw)]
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
            (' is not ', ' is '), (' are not ', ' are '), (' was not ', ' was '),
            (' were not ', ' were '), (' cannot ', ' can '), (' is ', ' is not '),
            (' are ', ' are not '), (' was ', ' was not '), (' were ', ' were not '),
            (' can ', ' cannot '), (' will ', ' will not '),
            (' has ', ' does not have '), (' have ', ' do not have '),
        ):
            if old in sentence.lower():
                idx      = sentence.lower().find(old)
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


def generate_fill_blank_question(fact: Dict, difficulty: str,
                                 all_facts: Optional[List[Dict]] = None) -> Optional[Dict]:
    """Generate a Fill in the Blank Question with informative distractors."""
    sentence = fact['sentence']
    words    = sentence.split()
    if len(words) < 5 or not fact.get('key_terms'):
        return None

    candidates     = list(fact['key_terms'])
    correct_answer = candidates[0]

    pattern = re.compile(rf'\b{re.escape(correct_answer)}\b', re.IGNORECASE)
    if not pattern.search(sentence):
        return None
    question_text = pattern.sub("_____", sentence, count=1)
    question      = f"Fill in the blank: {question_text}"

    distractors: List[str] = []
    if fact.get('type') == 'numerical' and fact.get('numbers'):
        try:
            base_num     = float(re.findall(r'\d+(?:\.\d+)?', correct_answer)[0])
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
        wider_terms: List[str] = []
        for other in (all_facts or []):
            if other is fact:
                continue
            for t in other.get('key_terms', []):
                if t.lower() == correct_answer.lower() or t.lower() in QUIZ_STOPWORDS:
                    continue
                if any(t.lower() == d.lower() for d in distractors):
                    continue
                wider_terms.append(t)
        random.shuffle(wider_terms)
        for t in wider_terms:
            if len(distractors) >= 3:
                break
            distractors.append(t)

    generic_pool = [
        'information','evidence','reasoning','analysis','judgement',
        'argument','context','principle','framework','mechanism',
    ]
    random.shuffle(generic_pool)
    for d in generic_pool:
        if len(distractors) >= 3:
            break
        if d.lower() != correct_answer.lower() and d not in distractors:
            distractors.append(d)

    distractors = distractors[:3]
    options     = [f"A) {correct_answer}"] + [f"{chr(66+i)}) {d}" for i, d in enumerate(distractors)]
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


def generate_enhanced_quiz_fallback(text: str, num_questions: int = 5,
                                    difficulty: str = "hard",
                                    question_type: str = "all") -> dict:
    """Local fallback quiz — runs in <1s, no API needed. Honours question_type."""
    facts = extract_key_facts(text)
    if len(facts) < num_questions:
        num_questions = max(1, len(facts))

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
            questions.append(q); used_facts.add(id(fact))

    for fact in facts:
        if len([q for q in questions if q['type'] == 'true_false']) >= num_tf:
            break
        if id(fact) in used_facts:
            continue
        q = generate_true_false_question(fact, difficulty)
        if q:
            questions.append(q); used_facts.add(id(fact))

    for fact in facts:
        if len([q for q in questions if q['type'] == 'fill_blank']) >= num_fib:
            break
        if id(fact) in used_facts:
            continue
        q = generate_fill_blank_question(fact, difficulty, facts)
        if q:
            questions.append(q); used_facts.add(id(fact))

    random.shuffle(questions)
    for i, q in enumerate(questions, 1):
        label         = q['type'].upper().replace('_', ' ')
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