"""
Plain-language explanation of a reading.

Uses Google Gemini when GEMINI_API_KEY is set. Otherwise it falls back to
rule-based text, so the app always works.

Set the key in the terminal before starting the server (never put it in frontend code):
    PowerShell:  $env:GEMINI_API_KEY = "your-key"
"""
import json
import os
import urllib.request

GEMINI_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")


def rule_based_insight(d: dict) -> dict:
    bpm = d.get("bpm")
    accepted = d.get("accepted")
    quality = d.get("quality_label", "poor")

    if not accepted or bpm is None:
        return {
            "text": (
                "The video was too noisy, or your face or fingertip was not clearly visible, "
                "so no pulse was shown. This is a measurement problem, not a health result."
            ),
            "tips": [
                "Use even, bright light and avoid backlight.",
                "Keep still for the whole 30 seconds.",
                "For fingertip, cover the lens fully and press lightly.",
            ],
        }

    if bpm < 50:
        text = (
            f"{bpm} BPM is below the typical resting range of 60 to 100 BPM. "
            "This can be normal for very fit people. If you feel dizzy, faint or unwell, "
            "contact a doctor."
        )
        tips = ["Repeat the scan after sitting quietly for five minutes.", "Seek medical advice if symptoms appear."]
    elif bpm <= 100:
        text = (
            f"{bpm} BPM is within the typical resting range of 60 to 100 BPM for adults. "
            f"Signal quality was {quality}."
        )
        tips = ["Repeat the scan at the same time of day to track trends.", "Stay hydrated and rest before measuring."]
    else:
        text = (
            f"{bpm} BPM is above the typical resting range. Caffeine, stress, heat, or recent exercise "
            "can cause this. If it stays high, or you have chest pain, breathlessness or dizziness, "
            "seek medical care."
        )
        tips = ["Sit down and breathe slowly for two minutes, then repeat the scan.", "Avoid caffeine before measuring."]

    return {"text": text, "tips": tips}


def gemini_insight(d: dict) -> str | None:
    if not GEMINI_KEY:
        return None

    prompt = (
        "You are a friendly wellness assistant inside a heart-rate app. "
        "Explain this camera-based reading in plain English in at most three short sentences. "
        "Do not diagnose or recommend treatment. If the reading is unreliable, say so and suggest retrying. "
        f"Reading data: {json.dumps(d)}"
    )
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": 160, "temperature": 0.4},
    }).encode("utf-8")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_KEY}"
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})

    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        return None


def build_insight(d: dict) -> dict:
    rules = rule_based_insight(d)
    ai_text = gemini_insight(d)
    if ai_text:
        return {"text": ai_text, "tips": rules["tips"], "source": "gemini"}
    return {"text": rules["text"], "tips": rules["tips"], "source": "rules"}