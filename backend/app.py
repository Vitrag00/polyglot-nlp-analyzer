from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import random
import re
from langdetect import detect, LangDetectException
from deep_translator import GoogleTranslator


class AnalyzeRequest(BaseModel):
    text: str


SUPPORTED_LANGUAGES: Dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "ar": "Arabic",
    "fr": "French",
    "es": "Spanish",
    "de": "German",
}

LANG_PATTERNS: List[Tuple[str, str, re.Pattern[str]]] = [
    ("hi", "Hindi", re.compile(r"[\u0900-\u097F]")),
    ("ar", "Arabic", re.compile(r"[\u0600-\u06FF]")),
    ("fr", "French", re.compile(r"\b(bonjour|merci|je suis|c'est|tres|vous|salut)\b", re.IGNORECASE)),
    ("es", "Spanish", re.compile(r"\b(hola|gracias|estoy|muy|pero|que|como|porque|ahora)\b", re.IGNORECASE)),
    ("de", "German", re.compile(r"\b(hallo|danke|ich bin|sehr|nicht|warum|wie|guten)\b", re.IGNORECASE)),
]

POSITIVE_WORDS = [
    "love",
    "great",
    "amazing",
    "happy",
    "excellent",
    "wonderful",
    "good",
    "fantastic",
    "खुश",
    "अच्छा",
    "bien",
    "feliz",
    "bueno",
    "gut",
    "schon",
    "جيد",
    "سعيد",
]

NEGATIVE_WORDS = [
    "hate",
    "bad",
    "terrible",
    "sad",
    "angry",
    "awful",
    "horrible",
    "worst",
    "दुखी",
    "बुरा",
    "mauvais",
    "triste",
    "malo",
    "schlecht",
    "traurig",
    "سيء",
    "حزين",
]

EMOTION_BANK: Dict[str, str] = {
    "joy": "😊",
    "sadness": "😢",
    "anger": "😠",
    "fear": "😨",
    "surprise": "😲",
    "disgust": "🤢",
    "love": "❤️",
    "neutral": "😐",
}

INTENTS = [
    "question",
    "complaint",
    "compliment",
    "request",
    "greeting",
    "farewell",
    "opinion",
    "statement",
    "suggestion",
    "gratitude",
]

RESPONSE_LOCALES = {
    "hi": lambda en: f"{en}  (हिंदी में जवाब)",
    "fr": lambda en: f"{en}  (reponse en francais)",
    "es": lambda en: f"{en}  (respuesta en espanol)",
    "de": lambda en: f"{en}  (Antwort auf Deutsch)",
    "ar": lambda en: f"{en}  (رد بالعربية)",
}


def detect_language(text: str) -> Tuple[str, str]:
    try:
        detected = detect(text)
        if detected in SUPPORTED_LANGUAGES:
            return detected, SUPPORTED_LANGUAGES[detected]
    except LangDetectException:
        pass

    for code, name, pattern in LANG_PATTERNS:
        if pattern.search(text):
            return code, name
    return "en", "English"


def translate_to_english(text: str, src_lang: str) -> str:
    if src_lang == "en":
        return text
    try:
        translated = GoogleTranslator(source=src_lang, target="en").translate(text)
        return translated if translated else text
    except Exception:
        return text


def localize_response(text: str, target_lang: str) -> str:
    if target_lang == "en":
        return text
    try:
        translated = GoogleTranslator(source="en", target=target_lang).translate(text)
        return translated if translated else text
    except Exception:
        # Keep a clear fallback even if translation service fails.
        return RESPONSE_LOCALES.get(target_lang, lambda en: en)(text)


def score_sentiment(text: str) -> Tuple[str, float]:
    lower = text.lower()
    positive = sum(1 for word in POSITIVE_WORDS if word in lower)
    negative = sum(1 for word in NEGATIVE_WORDS if word in lower)
    if positive == 0 and negative == 0:
        return "neutral", round(60 + random.random() * 15, 1)
    if positive >= negative:
        return "positive", round(70 + min(25, positive * 8), 1)
    return "negative", round(70 + min(25, negative * 8), 1)


def pick_emotions(sentiment_raw: str) -> List[Dict[str, object]]:
    if sentiment_raw == "positive":
        primary = ["joy", "love", "surprise"]
    elif sentiment_raw == "negative":
        primary = ["anger", "sadness", "disgust"]
    else:
        primary = ["neutral", "surprise", "joy"]
    scores = [78 + random.random() * 18, 35 + random.random() * 20, 12 + random.random() * 15]
    return [
        {"emotion": emotion, "emoji": EMOTION_BANK[emotion], "score": round(scores[index], 1)}
        for index, emotion in enumerate(primary)
    ]


def pick_intent(text: str) -> Dict[str, object]:
    lower = text.lower()
    primary = "statement"
    if re.search(r"\?|how|what|why|when|where|कैसे|क्या|que|como|wie|was", lower):
        primary = "question"
    elif re.search(r"thanks|thank you|धन्यवाद|merci|gracias|danke|شكرا", lower):
        primary = "gratitude"
    elif re.search(r"hello|hi |hey|नमस्ते|bonjour|hola|hallo|مرحبا", lower):
        primary = "greeting"
    elif re.search(r"please|could you|can you|कृपया|por favor|bitte", lower):
        primary = "request"
    elif re.search(r"love|great|amazing|wonderful|excellent", lower):
        primary = "compliment"
    elif re.search(r"hate|bad|terrible|awful|horrible", lower):
        primary = "complaint"

    others = [intent for intent in INTENTS if intent != primary]
    random.shuffle(others)
    top3 = [
        (primary, round(72 + random.random() * 22, 1)),
        (others[0], round(20 + random.random() * 25, 1)),
        (others[1], round(8 + random.random() * 18, 1)),
    ]
    return {"intent": primary, "score": top3[0][1], "top3": top3}


def generate_response(sentiment_raw: str, intent: str) -> str:
    if intent == "greeting":
        return "Hello! It's great to hear from you. How can I help today?"
    if intent == "gratitude":
        return "You're very welcome - happy to help anytime!"
    if intent == "question":
        return "That's a thoughtful question. Here's what I think based on your message."
    if intent == "complaint":
        return "I'm sorry you're experiencing this. Let's see what we can do to make it better."
    if intent == "compliment":
        return "Thank you so much! That really means a lot."
    if intent == "request":
        return "Absolutely - I'll do my best to assist with that right away."
    if sentiment_raw == "positive":
        return "It sounds like things are going well. Wonderful to hear!"
    if sentiment_raw == "negative":
        return "I hear you. That sounds difficult - I'm here to listen."
    return "Thanks for sharing. Tell me a little more so I can respond better."


def detect_sarcasm(text: str) -> Tuple[bool, float, Optional[str]]:
    lower = text.lower()

    phrase_hits = [
        r"\byeah right\b",
        r"\bas if\b",
        r"\bsure\b",
        r"\bobviously\b",
        r"\bjust great\b",
        r"\bthanks a lot\b",
        r"\bwhat a surprise\b",
        r"\blove that for me\b",
    ]
    multilingual_phrase_hits = [
        # Hindi / Hinglish
        r"\bhaan haan\b",
        r"\bachha ji\b",
        r"\bwah\b",
        r"\bkya baat hai\b",
        # French
        r"\boui bien sur\b",
        r"\bquelle surprise\b",
        r"\bc'est genial\b",
        # Spanish
        r"\bsi claro\b",
        r"\bque sorpresa\b",
        r"\bgenial\b",
        # German
        r"\bja klar\b",
        r"\bwie uberraschend\b",
        r"\btoll\b",
        # Arabic (with/without diacritics variations kept simple)
        r"يا سلام",
        r"طبع[اأ]?",
        r"يا لها من مفاج[اأ]ة",
    ]
    negative_context = r"\b(bad|terrible|awful|worst|hate|sucks|broken|problem|issue)\b"
    positive_context = r"\b(great|amazing|wonderful|perfect|awesome|love)\b"
    multilingual_negative_context = (
        r"\b(malo|terrible|horrible|pire|schlecht|kaputt|problema|probleme|"
        r"bura|bekar|kharab)\b|"
        r"(سيء|مشكلة|عطل)"
    )
    multilingual_positive_context = (
        r"\b(genial|excelente|perfecto|magnifique|super|toll|wunderbar|"
        r"acha|badhiya)\b|"
        r"(رائع|ممتاز)"
    )

    score = 0.0
    reason: Optional[str] = None
    explicit_phrase = False
    has_negative = bool(re.search(negative_context, lower) or re.search(multilingual_negative_context, lower))
    has_positive = bool(re.search(positive_context, lower) or re.search(multilingual_positive_context, lower))
    has_exaggerated_punct = bool(re.search(r"(?:!{2,}|\?{2,}|\.{3,})", text))
    has_contradiction = has_positive and has_negative

    if any(re.search(pattern, lower) for pattern in phrase_hits):
        score += 55
        reason = "explicit sarcasm phrase"
        explicit_phrase = True
    if any(re.search(pattern, lower) for pattern in multilingual_phrase_hits):
        score += 50
        reason = reason or "multilingual sarcasm phrase"
        explicit_phrase = True
    if re.search(r'"[^"]+"', text) and (re.search(positive_context, lower) or re.search(multilingual_positive_context, lower)):
        score += 18
        reason = reason or "quoted positive wording"
    if has_exaggerated_punct:
        score += 12
        reason = reason or "exaggerated punctuation"
    if re.search(positive_context, lower) and re.search(negative_context, lower):
        score += 30
        reason = reason or "positive-negative contradiction"
    if re.search(multilingual_positive_context, lower) and re.search(multilingual_negative_context, lower):
        score += 30
        reason = reason or "multilingual positive-negative contradiction"
    if re.search(r"\b(wow|nice|great)\b", lower) and re.search(negative_context, lower):
        score += 12
        reason = reason or "mock positive lead-in"
    if re.search(r"\b(of course|sure)\b", lower) and (
        re.search(negative_context, lower) or re.search(multilingual_negative_context, lower)
    ):
        score += 18
        reason = reason or "dismissive certainty with negative context"

    # Conservative guardrails to reduce false positives on genuinely positive text.
    if not explicit_phrase and not has_contradiction and has_positive and not has_negative:
        score -= 26
        reason = None
    if not explicit_phrase and has_exaggerated_punct and not has_negative:
        score -= 12
        reason = None

    score = min(99.0, max(score, 4.0))
    threshold = get_sarcasm_threshold()
    return score >= threshold, round(score, 1), reason


def get_sarcasm_threshold() -> float:
    raw = os.getenv("SARCASM_THRESHOLD", "45")
    try:
        value = float(raw)
    except ValueError:
        return 45.0
    return min(95.0, max(5.0, value))


app = FastAPI(title="Communication Analyzer API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze")
def analyze(payload: AnalyzeRequest) -> Dict[str, object]:
    text = payload.text.strip()
    code, language = detect_language(text)
    english_text = translate_to_english(text, code)

    sentiment_raw, sentiment_score = score_sentiment(english_text)
    emotions = pick_emotions(sentiment_raw)
    intent = pick_intent(english_text)
    sarcastic, sarcasm_score, sarcasm_reason = detect_sarcasm(english_text)
    sarcasm_threshold = get_sarcasm_threshold()

    label_emoji = "✅" if sentiment_raw == "positive" else "⚠️" if sentiment_raw == "negative" else "➖"
    label_name = sentiment_raw.capitalize()

    response_english = generate_response(sentiment_raw, str(intent["intent"]))
    response_final = localize_response(response_english, code)

    return {
        "original_text": text,
        "english_text": english_text,
        "language": language,
        "lang_code": code,
        "sentiment": {
            "label": f"{label_emoji} {label_name}",
            "raw": sentiment_raw,
            "score": sentiment_score,
        },
        "emotions": emotions,
        "intent": intent,
        "sarcasm": {
            "sarcastic": sarcastic,
            "score": sarcasm_score,
            "threshold": sarcasm_threshold,
            "reason": sarcasm_reason,
        },
        "response_english": response_english,
        "response_final": response_final,
    }
