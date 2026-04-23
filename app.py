# ============================================================
# NLP-Based Multilingual Communication Analyzer & Responder
# By: Vitrag Shah (2023300218) & Yessica Sule (2023300239)
# ============================================================

import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from langdetect import detect
from deep_translator import GoogleTranslator
import streamlit as st
from streamlit_chat import message
import time

# ─────────────────────────────────────────────
# 1. LANGUAGE DETECTION MODULE
# ─────────────────────────────────────────────
SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "fr": "French",
    "es": "Spanish",
    "de": "German",
    "ar": "Arabic"
}

def detect_language(text: str) -> str:
    """Detect language of input text."""
    try:
        lang = detect(text)
        return lang if lang in SUPPORTED_LANGUAGES else "en"
    except Exception:
        return "en"

# ─────────────────────────────────────────────
# 2. TRANSLATION MODULE
# ─────────────────────────────────────────────
def translate_to_english(text: str, src_lang: str) -> str:
    """Translate any supported language -> English for NLP processing."""
    if src_lang == "en":
        return text
    try:
        translated = GoogleTranslator(source=src_lang, target="en").translate(text)
        return translated
    except Exception as e:
        print(f"Translation error: {e}")
        return text

def translate_from_english(text: str, tgt_lang: str) -> str:
    """Translate English response -> user's original language."""
    if tgt_lang == "en":
        return text
    try:
        translated = GoogleTranslator(source="en", target=tgt_lang).translate(text)
        return translated
    except Exception as e:
        print(f"Translation error: {e}")
        return text

# ─────────────────────────────────────────────
# 3. SENTIMENT ANALYSIS MODULE
# ─────────────────────────────────────────────
@st.cache_resource
def load_sentiment_model():
    """Load BERT-based sentiment model (cached for performance)."""
    return pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        device=-1  # CPU
    )

def analyze_sentiment(text: str, model) -> dict:
    """Returns: {label: 'positive'/'negative'/'neutral', score: float}"""
    result = model(text[:512])[0]  # truncate to 512 tokens
    label_map = {
        "positive": "Positive",
        "negative": "Negative",
        "neutral":  "Neutral"
    }
    label = result['label'].lower()
    return {
        "label": label_map.get(label, label),
        "raw":   label,
        "score": round(result['score'] * 100, 2)
    }

# ─────────────────────────────────────────────
# 4. EMOTION DETECTION MODULE
# ─────────────────────────────────────────────
@st.cache_resource
def load_emotion_model():
    """Load emotion detection model."""
    return pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=3,
        device=-1  # CPU
    )

EMOTION_EMOJIS = {
    "joy":      "😊",
    "sadness":  "😢",
    "anger":    "😠",
    "fear":     "😨",
    "surprise": "😲",
    "disgust":  "🤢",
    "neutral":  "😐",
    "love":     "❤️"
}

def detect_emotion(text: str, model) -> list:
    """Returns top 3 emotions with scores."""
    results = model(text[:512])[0]
    return [
        {
            "emotion": r['label'],
            "emoji":   EMOTION_EMOJIS.get(r['label'], "•"),
            "score":   round(r['score'] * 100, 2)
        }
        for r in results
    ]

# ─────────────────────────────────────────────
# 5. INTENT CLASSIFICATION MODULE
# ─────────────────────────────────────────────
@st.cache_resource
def load_intent_model():
    """Zero-shot intent classifier using lightweight DistilBERT (CPU-friendly)."""
    return pipeline(
        "zero-shot-classification",
        model="typeform/distilbert-base-uncased-mnli",  # CPU-compatible replacement for bart-large-mnli
        device=-1  # CPU
    )

INTENT_LABELS = [
    "greeting", "complaint", "question", "request for help",
    "feedback", "farewell", "booking or reservation",
    "emergency", "general conversation", "appreciation"
]

def classify_intent(text: str, model) -> dict:
    """Classify user intent using zero-shot classification."""
    result = model(text, INTENT_LABELS)
    return {
        "intent": result['labels'][0],
        "score":  round(result['scores'][0] * 100, 2),
        "top3":   list(zip(result['labels'][:3], [round(s * 100, 2) for s in result['scores'][:3]]))
    }

# ─────────────────────────────────────────────
# 6. SARCASM DETECTION MODULE
# ─────────────────────────────────────────────
@st.cache_resource
def load_sarcasm_model():
    return pipeline(
        "text-classification",
        model="jkhan447/sarcasm-detection-RoBerta-base-CR",
        device=-1  # CPU
    )

def detect_sarcasm(text: str, model) -> dict:
    try:
        result = model(text[:512])[0]
        is_sarcastic = result['label'] in ['LABEL_1', 'sarcasm', '1']
        return {"sarcastic": is_sarcastic, "score": round(result['score'] * 100, 2)}
    except Exception:
        return {"sarcastic": False, "score": 0.0}

# ─────────────────────────────────────────────
# 7. CONTEXT-AWARE RESPONSE GENERATOR
# ─────────────────────────────────────────────
RESPONSE_TEMPLATES = {
    ("greeting",            "positive"): "Hello! Great to hear from you! How can I assist you today?",
    ("greeting",            "neutral"):  "Hello! How can I help you today?",
    ("greeting",            "negative"): "Hello. I can see you might be going through something. I'm here to help.",
    ("complaint",           "negative"): "I'm really sorry to hear about your experience. Could you share more details so I can help resolve this?",
    ("complaint",           "neutral"):  "Thank you for bringing this to my attention. Let me look into it for you.",
    ("question",            "positive"): "Great question! Let me help you with that.",
    ("question",            "neutral"):  "I'll do my best to answer your question.",
    ("question",            "negative"): "I understand your concern. Let me try to clarify this for you.",
    ("request for help",    "negative"): "I can hear that you're struggling. I'm here to help — please tell me more.",
    ("request for help",    "neutral"):  "Of course! I'd be happy to assist. What do you need help with?",
    ("feedback",            "positive"): "Thank you so much for your kind feedback! It means a lot to us.",
    ("feedback",            "negative"): "Thank you for your honest feedback. We'll work on improving this.",
    ("farewell",            "positive"): "It was a pleasure talking to you! Take care!",
    ("farewell",            "neutral"):  "Goodbye! Feel free to reach out anytime.",
    ("emergency",           "negative"): "This sounds urgent. Please contact emergency services if needed. I'm here to support you.",
    ("appreciation",        "positive"): "You're very welcome! Happy to help anytime!",
    ("booking or reservation", "neutral"): "I'd be happy to help with your booking. Could you share the details?",
    ("general conversation","positive"): "That's great to hear! Tell me more.",
    ("general conversation","neutral"):  "Interesting! What else would you like to talk about?",
    ("general conversation","negative"): "I understand. I'm here to listen and help if I can.",
}

def generate_response(intent: str, sentiment: str, emotion: str, sarcastic: bool, original_text: str) -> str:
    """Generate context-aware response based on NLP analysis."""
    if sarcastic:
        return "I notice a bit of sarcasm there! But seriously, how can I actually help you today?"

    if emotion in ["sadness", "fear", "anger"]:
        emotion_responses = {
            "sadness": "I can sense you're feeling down. I'm here for you. Would you like to talk about it?",
            "fear":    "It sounds like you're worried about something. Take a deep breath — I'm here to help.",
            "anger":   "I understand you're frustrated. Let's work through this together."
        }
        if emotion in emotion_responses:
            return emotion_responses[emotion]

    key = (intent, sentiment)
    if key in RESPONSE_TEMPLATES:
        return RESPONSE_TEMPLATES[key]

    return (
        f"Thank you for your message. Based on what I understand, you're expressing "
        f"{sentiment} feelings about {intent}. How can I assist you further?"
    )

# ─────────────────────────────────────────────
# 8. FULL NLP PIPELINE
# ─────────────────────────────────────────────
def run_nlp_pipeline(user_text: str, sentiment_model, emotion_model, intent_model, sarcasm_model) -> dict:
    """
    Complete pipeline:
    Input text -> detect lang -> translate -> analyze -> respond -> translate back
    """
    lang_code  = detect_language(user_text)
    lang_name  = SUPPORTED_LANGUAGES.get(lang_code, "Unknown")
    english_text = translate_to_english(user_text, lang_code)

    sentiment = analyze_sentiment(english_text, sentiment_model)
    emotions  = detect_emotion(english_text, emotion_model)
    intent    = classify_intent(english_text, intent_model)
    sarcasm   = detect_sarcasm(english_text, sarcasm_model)

    top_emotion  = emotions[0]['emotion'] if emotions else "neutral"
    response_en  = generate_response(
        intent['intent'], sentiment['raw'], top_emotion,
        sarcasm['sarcastic'], english_text
    )
    response_final = translate_from_english(response_en, lang_code)

    return {
        "original_text":    user_text,
        "english_text":     english_text,
        "language":         lang_name,
        "lang_code":        lang_code,
        "sentiment":        sentiment,
        "emotions":         emotions,
        "intent":           intent,
        "sarcasm":          sarcasm,
        "response_english": response_en,
        "response_final":   response_final,
    }

# ─────────────────────────────────────────────
# 9. STREAMLIT UI
# ─────────────────────────────────────────────
def run_app():
    st.set_page_config(
        page_title="NLP Communication Analyzer",
        page_icon="🧠",
        layout="wide"
    )

    st.markdown("""
    <style>
    .main { background-color: #f5f5f0; }
    .stApp { background-color: #f5f5f0; }
    .analysis-box {
        background-color: #3d5a3e;
        color: white;
        padding: 15px;
        border-radius: 12px;
        margin: 8px 0;
    }
    .response-box {
        background-color: #2c4a2e;
        color: white;
        padding: 20px;
        border-radius: 12px;
        font-size: 1.1em;
        margin-top: 10px;
    }
    h1 { color: #2c4a2e; }
    </style>
    """, unsafe_allow_html=True)

    st.title("🧠 NLP-Based Communication Analyzer & Responder")
    st.markdown("**Multilingual | Sentiment | Intent | Emotion | Sarcasm Detection**")
    st.divider()

    with st.spinner("Loading NLP models... (first time takes ~2 min)"):
        sentiment_model = load_sentiment_model()
        emotion_model   = load_emotion_model()
        intent_model    = load_intent_model()
        sarcasm_model   = load_sarcasm_model()

    with st.sidebar:
        st.header("Project Info")
        st.write("**Vitrag Shah** — 2023300218")
        st.write("**Yessica Sule** — 2023300239")
        st.divider()
        st.header("Supported Languages")
        for code, name in SUPPORTED_LANGUAGES.items():
            st.write(f"• {name} (`{code}`)")
        st.divider()
        st.header("NLP Modules")
        st.write("• Sentiment Analysis (RoBERTa)")
        st.write("• Emotion Detection (DistilRoBERTa)")
        st.write("• Intent Classification (DistilBERT-MNLI)")
        st.write("• Sarcasm Detection (RoBERTa)")
        st.write("• Language Detection (langdetect)")
        st.write("• Translation (GoogleTranslator)")

    if "history" not in st.session_state:
        st.session_state.history = []

    col1, col2 = st.columns([4, 1])
    with col1:
        user_input = st.text_input(
            "Type your message (any language):",
            placeholder="e.g., Je suis très mécontent du service. / मुझे मदद चाहिए / I need help"
        )
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        send = st.button("Analyze & Respond", use_container_width=True)

    if send and user_input.strip():
        with st.spinner("Running NLP pipeline..."):
            result = run_nlp_pipeline(
                user_input,
                sentiment_model,
                emotion_model,
                intent_model,
                sarcasm_model
            )

        st.session_state.history.append(result)

        st.subheader("NLP Analysis Results")
        col_a, col_b, col_c, col_d = st.columns(4)

        with col_a:
            st.markdown(f"""<div class="analysis-box">
                <b>Language</b><br>
                {result['language']}<br>
                <small>Code: {result['lang_code']}</small>
            </div>""", unsafe_allow_html=True)

        with col_b:
            s = result['sentiment']
            st.markdown(f"""<div class="analysis-box">
                <b>Sentiment</b><br>
                {s['label']}<br>
                <small>Confidence: {s['score']}%</small>
            </div>""", unsafe_allow_html=True)

        with col_c:
            top_e = result['emotions'][0]
            st.markdown(f"""<div class="analysis-box">
                <b>Top Emotion</b><br>
                {top_e['emoji']} {top_e['emotion'].capitalize()}<br>
                <small>Confidence: {top_e['score']}%</small>
            </div>""", unsafe_allow_html=True)

        with col_d:
            intent_data  = result['intent']
            sarcasm_flag = "Yes" if result['sarcasm']['sarcastic'] else "No"
            st.markdown(f"""<div class="analysis-box">
                <b>Intent</b><br>
                {intent_data['intent'].title()}<br>
                <small>Sarcasm: {sarcasm_flag}</small>
            </div>""", unsafe_allow_html=True)

        st.subheader("Emotion Breakdown")
        for e in result['emotions']:
            st.progress(int(e['score']), text=f"{e['emoji']} {e['emotion'].capitalize()} — {e['score']}%")

        with st.expander("Intent Classification Details"):
            for intent_label, score in result['intent']['top3']:
                st.progress(int(score), text=f"{intent_label.title()} — {score}%")

        if result['lang_code'] != 'en':
            with st.expander("Translation Trace"):
                st.write(f"**Original ({result['language']}):** {result['original_text']}")
                st.write(f"**Translated to English:** {result['english_text']}")
                st.write(f"**Response (English):** {result['response_english']}")

        st.subheader("Generated Response")
        st.markdown(f"""<div class="response-box">
            {result['response_final']}
        </div>""", unsafe_allow_html=True)

        st.divider()

    if st.session_state.history:
        st.subheader("Conversation History")
        for i, h in enumerate(reversed(st.session_state.history)):
            with st.expander(f"Turn {len(st.session_state.history)-i}: \"{h['original_text'][:50]}...\""):
                st.write(f"**Language:** {h['language']}")
                st.write(f"**Sentiment:** {h['sentiment']['label']}")
                st.write(f"**Intent:** {h['intent']['intent'].title()}")
                st.write(f"**Response:** {h['response_final']}")

        if st.button("Clear History"):
            st.session_state.history = []
            st.rerun()


if __name__ == "__main__":
    run_app()
