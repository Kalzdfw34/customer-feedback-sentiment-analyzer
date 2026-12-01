"""
Customer feedback web app
-------------------------
- Loads the trained TF-IDF vectorizer + sentiment model from /models
- POST /api/analyze  -> returns sentiment, confidence, per-class scores
- Sends a Telegram message to the business owner when feedback is negative

Run from the PROJECT ROOT (the customer-feedback-nlp folder):
    uvicorn src.api.feedback_app:app --reload
"""
import csv
import html
import importlib
import logging
import os
import pickle
import re
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx
import joblib
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

# ---------------------------------------------------------------- setup
ROOT = Path(__file__).resolve().parents[2]          # customer-feedback-nlp/
sys.path.insert(0, str(ROOT))                        # lets us import src.*
load_dotenv(ROOT / ".env")

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # httpx logs URLs, which contain the bot token
log = logging.getLogger("feedback-app")

MODEL_PATH = ROOT / "models" / "sentiment_model.pkl"
VECTORIZER_PATH = ROOT / "models" / "tfidf_vectorizer.pkl"
LOG_FILE = ROOT / "data" / "feedback_log.csv"
STATIC_DIR = Path(__file__).resolve().parent / "static"

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
# Only alert when the model is at least this sure the feedback is negative (0 = always alert)
ALERT_MIN_CONFIDENCE = float(os.getenv("ALERT_MIN_CONFIDENCE", "0"))


# ---------------------------------------------------------------- model
def _load_pickle(path: Path):
    try:
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as f:
            return pickle.load(f)


model = _load_pickle(MODEL_PATH)
vectorizer = _load_pickle(VECTORIZER_PATH)
log.info("Loaded model %s with classes %s", type(model).__name__, list(getattr(model, "classes_", [])))


# ---------------------------------------------------------------- text cleaning
def _fallback_clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _find_project_cleaner():
    """Reuse the cleaning function from src/data/preprocess.py so the text is
    prepared exactly as it was during training."""
    candidates = ["clean_text", "preprocess_text", "preprocess", "clean_review",
                  "clean", "text_preprocess", "normalize_text"]
    try:
        module = importlib.import_module("src.data.preprocess")
    except Exception as exc:
        log.warning("Could not import src.data.preprocess (%s). Using fallback cleaner.", type(exc).__name__)
        return _fallback_clean, "fallback"
    for name in candidates:
        fn = getattr(module, name, None)
        if callable(fn):
            try:
                out = fn("Test sentence, it WAS great!!")
                if isinstance(out, (list, tuple)):
                    wrapped = lambda t, _f=fn: " ".join(_f(t))
                    return wrapped, f"src.data.preprocess.{name}"
                if isinstance(out, str):
                    return fn, f"src.data.preprocess.{name}"
            except Exception:
                continue
    log.warning("No usable cleaning function found in preprocess.py. Using fallback cleaner.")
    return _fallback_clean, "fallback"


clean_text, CLEANER_NAME = _find_project_cleaner()
log.info("Text cleaner in use: %s", CLEANER_NAME)


# ---------------------------------------------------------------- label mapping
def _parse_label_map(raw: str) -> dict:
    mapping = {}
    for pair in raw.split(","):
        if ":" in pair:
            k, v = pair.split(":", 1)
            mapping[k.strip()] = v.strip().lower()
    return mapping


LABEL_MAP_OVERRIDE = _parse_label_map(os.getenv("LABEL_MAP", ""))


def to_label(raw, classes) -> str:
    """Turn whatever the model outputs (0/1/2, 1-5 stars, 'Positive', ...) into
    'negative' | 'neutral' | 'positive'."""
    key = str(raw).strip()
    if key in LABEL_MAP_OVERRIDE:
        return LABEL_MAP_OVERRIDE[key]
    low = key.lower()
    if "neg" in low:
        return "negative"
    if "pos" in low:
        return "positive"
    if "neu" in low:
        return "neutral"
    try:
        num = int(float(key))
    except ValueError:
        return low
    nums = sorted(int(float(str(c))) for c in classes)
    if nums == [1, 2, 3, 4, 5]:                      # star ratings
        return "negative" if num <= 2 else "neutral" if num == 3 else "positive"
    if len(nums) == 2:                               # 0 = negative, 1 = positive
        return "negative" if num == nums[0] else "positive"
    if len(nums) == 3:                               # 0 / 1 / 2
        return ["negative", "neutral", "positive"][nums.index(num)]
    return low


def analyze_text(text: str) -> dict:
    cleaned = clean_text(text)
    if not cleaned.strip():
        raise ValueError("The feedback has no readable words after cleaning.")
    features = vectorizer.transform([cleaned])
    classes = list(model.classes_)

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)[0]
    else:  # e.g. LinearSVC: no probabilities, fall back to the hard prediction
        pred = model.predict(features)[0]
        probs = [1.0 if c == pred else 0.0 for c in classes]

    scores = {"negative": 0.0, "neutral": 0.0, "positive": 0.0}
    for cls, p in zip(classes, probs):
        label = to_label(cls, classes)
        scores[label] = scores.get(label, 0.0) + float(p)

    top = max(scores, key=scores.get)
    return {"sentiment": top, "confidence": round(scores[top], 4),
            "scores": {k: round(v, 4) for k, v in scores.items()}}


# ---------------------------------------------------------------- telegram
def telegram_configured() -> bool:
    return bool(TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)


async def send_telegram(text: str) -> bool:
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML"}
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(url, json=payload)
        if resp.status_code == 200:
            return True
        # Telegram explains problems in 'description' (e.g. "chat not found")
        log.error("Telegram rejected the message: %s", resp.json().get("description", resp.status_code))
    except Exception as exc:
        log.error("Telegram request failed: %s", type(exc).__name__)  # no URL: it holds the token
    return False


def build_alert(feedback: str, result: dict, name: Optional[str], contact: Optional[str]) -> str:
    lines = ["🚨 <b>Negative feedback received</b>", ""]
    lines.append(f"<b>Customer:</b> {html.escape(name) if name else 'Not given'}")
    if contact:
        lines.append(f"<b>Contact:</b> {html.escape(contact)}")
    lines.append(f"<b>Confidence:</b> {result['confidence'] * 100:.0f}% negative")
    lines.append(f"<b>Time:</b> {datetime.now().strftime('%d %b %Y, %I:%M %p')}")
    lines += ["", "<b>Feedback:</b>", html.escape(feedback)]
    return "\n".join(lines)


# ---------------------------------------------------------------- log file
_log_lock = threading.Lock()
LOG_COLUMNS = ["time", "name", "contact", "feedback", "sentiment", "confidence", "alert"]


def append_log(row: dict) -> None:
    with _log_lock:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        new_file = not LOG_FILE.exists()
        with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)


def read_log(limit: int = 20) -> list:
    if not LOG_FILE.exists():
        return []
    with _log_lock, open(LOG_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[-limit:][::-1]


# ---------------------------------------------------------------- API
app = FastAPI(title="Customer Feedback Analyzer")


class FeedbackIn(BaseModel):
    feedback: str = Field(..., min_length=3, max_length=2000)
    name: Optional[str] = Field(None, max_length=80)
    contact: Optional[str] = Field(None, max_length=120)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/analyze")
async def analyze(body: FeedbackIn):
    try:
        result = analyze_text(body.feedback)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    alert = "not_needed"
    if result["sentiment"] == "negative" and result["confidence"] >= ALERT_MIN_CONFIDENCE:
        if telegram_configured():
            message = build_alert(body.feedback, result, body.name, body.contact)
            alert = "sent" if await send_telegram(message) else "failed"
        else:
            alert = "not_configured"

    append_log({
        "time": datetime.now().isoformat(timespec="seconds"),
        "name": body.name or "", "contact": body.contact or "",
        "feedback": body.feedback, "sentiment": result["sentiment"],
        "confidence": result["confidence"], "alert": alert,
    })
    return {**result, "alert": alert}


@app.get("/api/recent")
def recent():
    return read_log(20)


@app.get("/api/health")
def health():
    """Open http://127.0.0.1:8000/api/health to check the setup."""
    classes = [str(c) for c in getattr(model, "classes_", [])]
    return {
        "model": type(model).__name__,
        "classes": classes,
        "classes_mapped_to": {c: to_label(c, classes) for c in classes},
        "cleaner": CLEANER_NAME,
        "telegram_configured": telegram_configured(),
        "alert_min_confidence": ALERT_MIN_CONFIDENCE,
    }


@app.post("/api/telegram-test")
async def telegram_test():
    if not telegram_configured():
        raise HTTPException(400, "Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env first.")
    ok = await send_telegram("✅ Test message from the Customer Feedback Analyzer. Alerts are working.")
    if not ok:
        raise HTTPException(502, "Telegram did not accept the message. Check the server console for the reason.")
    return {"status": "sent"}
