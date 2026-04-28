from __future__ import annotations

from typing import Dict, List, Tuple
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import random
import re


class AnalyzeRequest(BaseModel):
    text: str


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
    for code, name, pattern in LANG_PATTERNS:
        if pattern.search(text):
            return code, name
    return "en", "English"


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
    english_text = text if code == "en" else f"[translated from {code}] {text}"
    sentiment_raw, sentiment_score = score_sentiment(text)
    emotions = pick_emotions(sentiment_raw)
    intent = pick_intent(text)
    sarcastic = bool(re.search(r"yeah right|sure\.\.\.|as if|obviously", text, re.IGNORECASE))
    sarcasm_score = 78 if sarcastic else round(8 + random.random() * 12, 1)

    label_emoji = "✅" if sentiment_raw == "positive" else "⚠️" if sentiment_raw == "negative" else "➖"
    label_name = sentiment_raw.capitalize()

    response_english = generate_response(sentiment_raw, str(intent["intent"]))
    response_final = response_english if code == "en" else RESPONSE_LOCALES.get(code, lambda x: x)(response_english)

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
        },
        "response_english": response_english,
        "response_final": response_final,
    }
