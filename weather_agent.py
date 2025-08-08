# weather_agent.py
import os
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta, timezone
from collections import Counter

import requests
from dotenv import load_dotenv

from base_agent import BaseAgent
from nlu.classify_intent import extract_time_info, _norm

load_dotenv()
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")

class WeatherAgent(BaseAgent):
    def __init__(self):
        super().__init__()

    # ------------- PUBLIC ENTRY ------------- #
    def get_advice(self, user_query: str, weather_data: dict) -> str:
        if not isinstance(weather_data, dict) or weather_data.get("forecast") == "API data unavailable":
            return ("Sorry, weather data is not available. Please try again later.")

        city = (weather_data.get("location") or "").strip()
        desc = (weather_data.get("forecast") or "").strip()
        temp = weather_data.get("temperature_celsius", None)
        hum  = weather_data.get("humidity", None)
        wind = weather_data.get("wind_speed_ms", None)

        ti = extract_time_info(user_query)
        day_off = int(ti.get("day_offset", 0) or 0)
        span = (ti.get("span") or "unspecified").lower()

        norm_query = _norm(user_query)
        if "dhup" in norm_query or "धूप" in norm_query:
            return self._answer_for_today(user_query, city, desc, temp, hum, wind, specific_query="sun")

        # Check for future weather queries first.
        if day_off > 0 or span == "next_week":
            # If an API key or city is missing, we can't get a forecast.
            if not (OPENWEATHER_API_KEY and city):
                return self._answer_for_today(user_query, city, desc, temp, hum, wind, label="(Estimated)")

            # Get the city's coordinates for the forecast API.
            loc = self._geocode_city(city)
            if not loc:
                return self._answer_for_today(user_query, city, desc, temp, hum, wind, label="(Estimated)")

            # Try to fetch the forecast data.
            try:
                fc = self._fetch_5day_forecast(loc["lat"], loc["lon"])
            except Exception as e:
                print("❌ Forecast API error:", e)
                fc = None

            # If forecast data is not available, return a generic message.
            if not fc:
                return self._answer_for_today(user_query, city, desc, temp, hum, wind, label="(Estimated)")

            # Handle a full week's summary.
            if span == "next_week":
                week = self._summarize_next_week(fc)
                if week:
                    return self._answer_for_week(user_query, city, week)
                # Fallback to a single day if week summary fails.
                day_off = 1

            # Handle a specific future day (e.g., tomorrow, day after).
            day_summary = self._summarize_day(fc, offset_days=day_off)
            if day_summary:
                return self._answer_for_future_day(user_query, city, day_off, day_summary)

        # If none of the above conditions are met, fall back to today's weather.
        return self._answer_for_today(user_query, city, desc, temp, hum, wind)

    # ------------- TODAY (LLM + fallback) ------------- #
    def _answer_for_today(self, user_query, city, desc, temp, hum, wind, label: str = "", specific_query: str = None) -> str:
        header_stats = self._stats_line_en(desc, temp, hum, wind)
        
        if specific_query == "sun":
            llm_prompt = f"""
You are a weather advisor for Indian farmers (Agri-Voice Agent). The farmer's query is: "{user_query}"
Location: {city}  {label}

Summary of today's weather:
{header_stats}

Based on the data above, provide 3-5 clear and practical agricultural tips. The farmer asked about the sun's intensity, so pay special attention to temperature and humidity. Provide precautions related to working in strong sun and irrigation. Respond in English, but use simple, clear language that translates well to Hindi. Do not use complex sentences or jargon.
""".strip()
        else:
            llm_prompt = f"""
You are a weather advisor for Indian farmers (Agri-Voice Agent). The farmer's query is: "{user_query}"
Location: {city}  {label}

Summary of today's weather:
{header_stats}

Based on the data above, provide 3–5 clear and practical agricultural tips. Use simple, clear language that translates well to Hindi. Do not use complex sentences or jargon.
- When to spray/when to postpone
- Whether to irrigate or not
- What to do about harvesting/storage/drainage
Be clear if there is uncertainty. Respond in English.
""".strip()

        llm = self.generate_response(llm_prompt)
        if llm and not self._looks_like_error(llm):
            return llm

        return self._fallback_bullets_en(city, desc, temp, hum, wind)

    # ------------- FUTURE DAY (kal/parson) ------------- #
    def _answer_for_future_day(self, user_query, city, day_off, day_summary: Dict[str, Any]) -> str:
        label = {1: "tomorrow", 2: "day after"}.get(day_off, f"{day_off} days later")
        header = (
            f"Weather forecast for {label}:\n"
            f"- Date: {day_summary.get('date')}\n"
            f"- Dominant condition: {day_summary.get('dominant_desc')}\n"
            f"- Min/Max temp: {day_summary.get('min_temp')}°C / {day_summary.get('max_temp')}°C\n"
            f"- Avg humidity: {day_summary.get('avg_humidity')}%\n"
            f"- Max rain probability (POP): {round(day_summary.get('max_pop') * 100, 0) if day_summary.get('max_pop') is not None else 'N/A'}%\n"
            f"- Potential rain (total): {day_summary.get('rain_mm')} mm"
        )

        prompt = f"""
You are a weather advisor for Indian farmers (Agri-Voice Agent).
The farmer's query is: "{user_query}"
Location: {city}

{header}

Based on the above facts, provide 3–5 actionable agricultural tips (spraying/irrigation/drainage/harvesting/storage). Use simple, clear language that translates well to Hindi. Do not use complex sentences or jargon.
Be clear if there is uncertainty. Respond in English.
""".strip()

        llm = self.generate_response(prompt)
        if llm and not self._looks_like_error(llm):
            return llm

        bullets = self._fallback_from_summary_en(day_summary)
        body = "\n".join(f"* {b}" for b in bullets)
        return f"Hello farmer.\n\nSummary for {city} for {label}:\n{header}\n\n{body}\n\n(This advice is based on the available forecast data. Please consider local conditions.)"

    # ------------- WEEK SUMMARY (next week) ------------- #
    def _answer_for_week(self, user_query, city, week: List[Dict[str, Any]]) -> str:
        lines = []
        for d in week:
            lines.append(
                f"- {d.get('date')}: {d.get('dominant_desc')} | "
                f"{d.get('min_temp')}–{d.get('max_temp')}°C | "
                f"POP max: {round(d.get('max_pop', 0) * 100, 0)}% | Rain: {d.get('rain_mm')} mm"
            )
        weekly_block = "\n".join(lines)

        prompt = f"""
You are a weather advisor for Indian farmers (Agri-Voice Agent).
The farmer's query is: "{user_query}"
Location: {city}

Summary for next week (summarized from OpenWeather 5-day/3-hour):
{weekly_block}

Please provide 4–6 planning-oriented agricultural tips for the week:
- On which days to postpone/do spraying
- Timing and amount of irrigation (morning/evening)
- Harvesting/storage strategy
- Precautions on windy/rainy days
Use simple, clear language that translates well to Hindi. Do not use complex sentences or jargon.
Respond in English.
""".strip()

        llm = self.generate_response(prompt)
        if llm and not self._looks_like_error(llm):
            return llm

        tips = [
            "Postpone spraying on rainy/high-humidity days; do it when the weather is clear.",
            "Avoid midday irrigation on hot days; irrigate lightly in the morning/evening.",
            "Prioritize dry days for harvesting; reduce moisture before storage.",
            "Check security of standing crops/structures before windy/stormy days.",
        ]
        return (
            f"Hello farmer.\n\nSummary for {city} for next week:\n{weekly_block}\n\n" +
            "\n".join(f"* {t}" for t in tips) +
            "\n\n(This advice is based on the available forecast data. Please consider local conditions.)"
        )

    # ------------- HELPERS ------------- #
    def _looks_like_error(self, text: str) -> bool:
        t = (text or "").lower()
        return ("gemini error" in t) or ("sorry, i cannot" in t)

    def _stats_line_en(self, desc, temp, hum, wind) -> str:
        s_desc = f"Condition: {desc or 'N/A'}"
        s_temp = f"Temperature: {temp if temp is not None else 'N/A'}°C"
        s_hum = f"Humidity: {hum if hum is not None else 'N/A'}%"
        s_wind = f"Wind: {wind if wind is not None else 'N/A'} m/s"
        return f"- {s_desc}\n- {s_temp}\n- {s_hum}\n- {s_wind}"

    def _geocode_city(self, city: str) -> Optional[Dict[str, Any]]:
        try:
            if not (OPENWEATHER_API_KEY and city):
                return None
            url = (
                "http://api.openweathermap.org/geo/1.0/direct"
                f"?q={city}&limit=1&appid={OPENWEATHER_API_KEY}"
            )
            r = requests.get(url, timeout=8)
            r.raise_for_status()
            data = r.json() or []
            if not data:
                return None
            entry = data[0]
            return {"lat": entry.get("lat"), "lon": entry.get("lon")}
        except Exception:
            return None

    def _fetch_5day_forecast(self, lat: float, lon: float) -> Optional[Dict[str, Any]]:
        url = (
            "http://api.openweathermap.org/data/2.5/forecast"
            f"?lat={lat}&lon={lon}&appid={OPENWEATHER_API_KEY}&units=metric&lang=hi"
        )
        r = requests.get(url, timeout=8)
        r.raise_for_status()
        return r.json()

    def _slice_day(self, data: Dict[str, Any], offset_days: int) -> List[Dict[str, Any]]:
        tz_shift = data.get("city", {}).get("timezone", 0)
        tz = timezone(timedelta(seconds=tz_shift))
        target_date = (datetime.now(tz) + timedelta(days=offset_days)).date()
        slices = []
        for item in data.get("list", []):
            dt = datetime.fromtimestamp(item.get("dt", 0), tz=tz)
            if dt.date() == target_date:
                slices.append(item)
        return slices

    def _summarize_day(self, data: Dict[str, Any], offset_days: int) -> Optional[Dict[str, Any]]:
        slices = self._slice_day(data, offset_days)
        if not slices:
            return None

        temps = [s.get("main", {}).get("temp") for s in slices if s.get("main", {}).get("temp") is not None]
        hums  = [s.get("main", {}).get("humidity") for s in slices if s.get("main", {}).get("humidity") is not None]
        pops  = [s.get("pop") for s in slices if s.get("pop") is not None]

        rain_mm = 0.0
        descs = []
        for s in slices:
            rain = s.get("rain", {})
            if isinstance(rain, dict):
                rain_mm += float(rain.get("3h", 0.0))
            w = s.get("weather", [])
            if w and isinstance(w, list):
                descs.append(w[0].get("description"))

        return {
            "date": str((datetime.utcnow() + timedelta(days=offset_days)).date()),
            "min_temp": round(min(temps), 1) if temps else None,
            "max_temp": round(max(temps), 1) if temps else None,
            "avg_humidity": round(sum(hums) / len(hums), 1) if hums else None,
            "max_pop": round(max(pops), 2) if pops else None,
            "rain_mm": round(rain_mm, 1),
            "dominant_desc": Counter([d for d in descs if d]).most_common(1)[0][0] if descs else None,
        }

    def _summarize_next_week(self, data: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
        out = []
        for d in range(1, 6):
            s = self._summarize_day(data, d)
            if s:
                out.append(s)
        return out or None

    def _fallback_bullets_en(self, city, desc, temp, hum, wind):
        bullets = []
        rainish = any(k in (desc or "").lower() for k in ["rain", "drizzle", "storm", "thunder", "cloud"])
        if rainish:
            bullets.append("Postpone spraying — medicines/fertilizers wash off in rain/dense clouds.")
            bullets.append("Do not irrigate — there is a risk of waterlogging in the field due to moisture/rain.")
            bullets.append("Keep the drainage channels clean so water does not stand.")
        if isinstance(hum, (int, float)) and hum >= 75:
            bullets.append("The risk of disease/fungus increases in high humidity — maintain air circulation and cleanliness in the field.")
        if isinstance(temp, (int, float)) and temp >= 35:
            bullets.append("Avoid midday irrigation in intense heat; do light irrigation in the morning/evening.")
        if isinstance(temp, (int, float)) and temp <= 12:
            bullets.append("Use light irrigation/mulching/cover at night to protect from cold/frost.")
        if not bullets:
            bullets.append("Wait for the weather to clear before spraying.")
            bullets.append("Irrigate only if necessary, and avoid waterlogging.")
        header = f"Hello farmer.\n\nWeather details for {city} today:\n{self._stats_line_en(desc, temp, hum, wind)}\n\nSuggestions:\n"
        return f"{header}\n" + "\n".join(f"* {b}" for b in bullets[:5]) + "\n\n(This advice is based on available weather data. Please consider local conditions.)"

    def _fallback_from_summary_en(self, s: Dict[str, Any]) -> List[str]:
        outs = []
        if s.get("max_pop", 0) and s["max_pop"] >= 0.5:
            outs.append("High chance of rain — postpone spraying and irrigation.")
            outs.append("Ensure drainage systems are clear in advance.")
        else:
            outs.append("Low chance of rain — plan spraying/irrigation based on weather.")
        tmax = s.get("max_temp")
        tmin = s.get("min_temp")
        if isinstance(tmax, (int, float)) and tmax >= 35:
            outs.append("High heat is possible — postpone midday irrigation; do light irrigation in the morning/evening.")
        if isinstance(tmin, (int, float)) and tmin <= 12:
            outs.append("Risk of low temperature/frost — use light irrigation/mulching at night.")
        if not outs:
            outs.append("Normal weather — continue agricultural work with normal precautions.")
        return outs