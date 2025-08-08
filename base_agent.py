# base_agent.py
import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("GOOGLE_API_KEY not found. Add it to your .env")

model_name = os.getenv("GEMINI_MODEL", "models/gemini-2.5-pro")
genai.configure(api_key=api_key)

_PERMISSIVE = [
    {"category":"HARM_CATEGORY_HARASSMENT","threshold":"BLOCK_NONE"},
    {"category":"HARM_CATEGORY_HATE_SPEECH","threshold":"BLOCK_NONE"},
    {"category":"HARM_CATEGORY_SEXUALLY_EXPLICIT","threshold":"BLOCK_NONE"},
    {"category":"HARM_CATEGORY_DANGEROUS_CONTENT","threshold":"BLOCK_NONE"},
]

class BaseAgent:
    def __init__(self, model_name_override=None):
        self.model = genai.GenerativeModel(model_name_override or model_name)

    def _extract_text(self, resp):
        if not resp:
            return ""
        try:
            if getattr(resp, "text", None):
                return resp.text or ""
        except Exception:
            pass
        cands = getattr(resp, "candidates", None) or []
        if not cands:
            return ""
        parts = getattr(cands[0], "content", None)
        parts = getattr(parts, "parts", None) or []
        out = []
        for p in parts:
            t = getattr(p, "text", None)
            if t:
                out.append(t)
        return "\n".join(out).strip()

    def generate_response(self, prompt, safety_settings=None):
        safety = safety_settings or _PERMISSIVE
        try:
            resp = self.model.generate_content(prompt, safety_settings=safety)
            text = self._extract_text(resp)
            if text:
                return text
            # retry once
            retry = (
                "आप एक सुरक्षित, मददगार कृषि सहायक हैं। संवेदनशील विषयों से बचें और संक्षिप्त, "
                "तथ्य-आधारित उत्तर दें.\n\n" + str(prompt)
            )
            resp2 = self.model.generate_content(retry, safety_settings=safety)
            text2 = self._extract_text(resp2)
            if text2:
                return text2
            return "माफ़ कीजिए, अभी सही उत्तर नहीं दे पाया। कृपया अपना प्रश्न थोड़ा स्पष्ट करके दोबारा पूछें।"
        except Exception as e:
            return f"माफ़ कीजिए, अभी उत्तर देने में समस्या आ रही है: {e}"

    # alias some agents may call
    def call_llm(self, prompt, safety_settings=None):
        return self.generate_response(prompt, safety_settings=safety_settings)