# nlu/classify_intent.py
import os
import re
from typing import Dict, Optional, Tuple

__all__ = ["classify_intent", "extract_time_info", "extract_city_from_query", "is_confirmation_query"]

def _norm(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[^\w\s\u0900-\u097F]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _has(text: str, phrases) -> bool:
    return any(p in text for p in phrases)

def extract_city_from_query(text: str) -> Optional[str]:
    """
    Tries to extract a city name from the query. This is a simple regex-based approach.
    """
    t = _norm(text)
    
    # A list of cities in the dataset for a simple check.
    cities = ["patna", "bengaluru", "delhi"]
    for city in cities:
        if city in t:
            return city.title()
    
    return None

def is_confirmation_query(text: str) -> bool:
    """
    Detects if the user is confirming a location.
    """
    t = _norm(text)
    confirmation_phrases = ["haan", "yes", "theek hai", "ji haan", "yahi", "yahan", "yaha"]
    if _has(t, confirmation_phrases):
        return True
    
    return False

# ----- Time extractor (robust + ASR fixes) -----
_DEBUG_TIME = os.getenv("DEBUG_TIME", "0") == "1"
def _tlog(msg):
    if _DEBUG_TIME:
        print(f"[TIME] {msg}")

def extract_time_info(text: str) -> Dict[str, object]:
    t = _norm(text)
    _tlog(f"norm='{t}'")

    def has_weather_ask(tt: str) -> bool:
        return any(k in tt for k in [
            "barish","बारिश","mausam","मौसम","rain","tapman","tapmaan","taapman","तापमान",
            "dhup","dhoop","धूप","tez","तेज़"
        ])

    def has_rain_question(tt: str) -> bool:
        pats = [
            r"kya\s+.*barish\s+hogi", r"barish\s+hogi\s+kya",
            r"क्या\s+.*बारिश\s+होगी", r"बारिश\s+होगी\s+क्या",
        ]
        return any(re.search(p, tt) for p in pats)

    if re.search(r"\b(आज|aaj)\b", t):
        _tlog("→ today")
        return {"day_offset": 0, "span": "today"}

    if re.search(r"\b(कल|kal)\b", t):
        _tlog("→ tomorrow (kal)")
        return {"day_offset": 1, "span": "tomorrow"}

    if any(re.search(rf"\b{v}\b", t) for v in [
        r"परसों", r"परसो", r"parso", r"parson", r"parsoon", r"parso?n",
        r"par sun", r"par son", r"par shon", r"parsun"
    ]):
        _tlog("→ day_after (parson)")
        return {"day_offset": 2, "span": "day_after"}

    # ASR fix: 'taal/ताल/kaal/काल' ~= 'kal' if it's a weather query
    if has_weather_ask(t) and any(re.search(rf"\b{v}\b", t) for v in [r"ताल", r"taal", r"tal", r"kaal", r"काल"]):
        _tlog("→ tomorrow (kal via ताल/taal/kaal)")
        return {"day_offset": 1, "span": "tomorrow"}

    if any(w in t for w in [
        "अगले हफ्ते","अगला हफ्ता","आने वाले हफ्ते","आने वाला हफ्ता","इस हफ्ते","सप्ताह","साप्ताहिक",
        "agle hafte","agale hafte","aglay hafte","agli hafte","agla hafta",
        "aane wale hafte","is hafte","is hafta","saptah","saptaah",
        "weekly","next week","coming week"
    ]):
        _tlog("→ next_week")
        return {"day_offset": 1, "span": "next_week"}

    m1 = re.search(r"\b(\d{1,2})\s*(दिन|din)\s*(बाद|baad)\b", t)
    if m1:
        off = max(1, min(int(m1.group(1)), 7))
        _tlog(f"→ {off} days later")
        return {"day_offset": off, "span": "multi_day"}

    m2 = re.search(r"\bnext\s*(\d{1,2})\s*(day|days|din)\b", t)
    if m2:
        off = max(1, min(int(m2.group(1)), 7))
        _tlog(f"→ next {off} days")
        return {"day_offset": off, "span": "multi_day"}

    if has_rain_question(t) and not any(w in t for w in ["आज","aaj","कल","kal","परसों","parso","parson"]):
        _tlog("→ assume tomorrow (rain question w/o explicit time)")
        return {"day_offset": 1, "span": "tomorrow"}

    if "aaj kal" in t or "आजकल" in t:
        _tlog("→ today (aaj kal)")
        return {"day_offset": 0, "span": "today"}

    _tlog("→ unspecified")
    return {"day_offset": 0, "span": "unspecified"}

# ----- Intent classifier (stable & permissive) -----
def classify_intent(transcript: str) -> str:
    t = _norm(transcript)
    
    # Check for confirmation or location-setting queries first
    if is_confirmation_query(t):
        return "location_confirmation"
    
    if extract_city_from_query(t):
        return "location_change"

    if _has(t, [
        "price","rate","bhaav","bhav","daam","msp","mandi","market","bazaar",
        "loan","credit","kcc","insurance","bima","बीमा","लोन","कर्ज","भाव","दाम","मंडी"
    ]):
        return "market_and_finance"

    if _has(t, [
        "policy","scheme","yojana","sarkari","government","govt","pm kisan",
        "pmfby","fasal bima","योजना","सरकारी","नीति"
    ]):
        return "policy_info"

    weather_keys = [
        "mausam","weather","बारिश","barish","rain","तापमान","tapman","tapmaan","temperature",
        "हवा","wind","नमी","humidity","बादल","baadal","badal","cloud",
        "dhup","धूप","tez","तेज़","saaf","साफ"
    ]
    if _has(t, weather_keys):
        return "weather_forecast"
    if re.search(r"(aaj|kal|parso?n?).*(mausam|barish|rain|tapman|tapmaan|temperature|हवा|नमी|बारिश|तापमान|dhup|धूप)", t):
        return "weather_forecast"
    if re.search(r"(आज|कल|परसों).*(मौसम|बारिश|तापमान|हवा|नमी|धूप)", t):
        return "weather_forecast"
    if re.search(r"\b(ka mausam kaisa hai|का मौसम कैसा है)\b", t):
        return "weather_forecast"

    if _has(t, ["sinchai","irrigation","pani","पानी","सिंचाई","drip","sprinkler"]):
        return "irrigation_advice"

    if _has(t, ["mitti","soil","मिट्टी","भूमि","ph","salinity","fertility","pest","disease","कीट","रोग"]):
        return "soil_health"

    return "unknown"