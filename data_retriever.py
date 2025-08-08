# data_retriever.py
import os
import json
from typing import Optional, Dict, Any

import requests
from dotenv import load_dotenv

load_dotenv()
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")

# ---------------------------- Local dataset ----------------------------
try:
    with open("datasets/agri_data.json", "r", encoding="utf-8") as f:
        LOCAL_AGRI_DATA = json.load(f)
except FileNotFoundError:
    LOCAL_AGRI_DATA = {}
    print("⚠️ datasets/agri_data.json not found; hyperlocal lookups will return 'unavailable'.")

# ---------------------------- Geocoding ----------------------------
def get_location_data(
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    city: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Resolve a location dict using either GPS (reverse geocode) or city (forward geocode).
    Returns:
      { city, state, country, lat, lon }  OR  None on failure.
    No hardcoded fallbacks.
    """
    if not OPENWEATHER_API_KEY:
        print("❌ OPENWEATHER_API_KEY missing")
        return None

    try:
        if lat is not None and lon is not None:
            # Reverse geocoding
            url = (
                "http://api.openweathermap.org/geo/1.0/reverse"
                f"?lat={lat}&lon={lon}&limit=1&appid={OPENWEATHER_API_KEY}"
            )
            r = requests.get(url, timeout=6)
            r.raise_for_status()
            data = r.json()
            if data:
                d = data[0]
                return {
                    "city": d.get("name") or "",
                    "state": d.get("state") or "",
                    "country": d.get("country") or "IN",
                    "lat": float(lat),
                    "lon": float(lon),
                }
            print("❌ Reverse geocoding returned empty result")
            return None

        if city:
            # Forward geocoding
            url = (
                "http://api.openweathermap.org/geo/1.0/direct"
                f"?q={city}&limit=1&appid={OPENWEATHER_API_KEY}"
            )
            r = requests.get(url, timeout=6)
            r.raise_for_status()
            data = r.json()
            if data:
                d = data[0]
                return {
                    "city": d.get("name") or city,
                    "state": d.get("state") or "",
                    "country": d.get("country") or "IN",
                    "lat": d["lat"],
                    "lon": d["lon"],
                }
            print(f"❌ Geocoding returned empty result for city='{city}'")
            return None

        print("❌ Neither GPS nor city provided to get_location_data()")
        return None

    except requests.exceptions.RequestException as e:
        print(f"❌ Geocoding error: {e}")
        return None

# ---------------------------- Weather ----------------------------
def get_weather_data(location_data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Fetch current weather via OpenWeather using lat/lon in location_data.
    Returns a dict with forecast/temperature/etc. or 'API data unavailable'.
    """
    if not location_data or "lat" not in location_data or "lon" not in location_data:
        return {"forecast": "API data unavailable", "temperature_celsius": "N/A", "humidity": "N/A", "location": ""}

    if not OPENWEATHER_API_KEY:
        return {"forecast": "API data unavailable", "temperature_celsius": "N/A", "humidity": "N/A", "location": location_data.get("city","")}

    try:
        url = (
            "http://api.openweathermap.org/data/2.5/weather"
            f"?lat={location_data['lat']}&lon={location_data['lon']}"
            f"&appid={OPENWEATHER_API_KEY}&units=metric&lang=hi"
        )
        r = requests.get(url, timeout=6)
        r.raise_for_status()
        data = r.json()
        return {
            "forecast": data.get("weather", [{}])[0].get("description", ""),
            "temperature_celsius": data.get("main", {}).get("temp"),
            "humidity": data.get("main", {}).get("humidity"),
            "wind_speed_ms": data.get("wind", {}).get("speed"),
            "location": location_data.get("city", ""),
        }
    except requests.exceptions.RequestException as e:
        print(f"❌ Weather API error: {e}")
        return {"forecast": "API data unavailable", "temperature_celsius": "N/A", "humidity": "N/A", "location": location_data.get("city","")}

# ---------------------------- Local lookups ----------------------------
def _local_lookup(city: Optional[str], key: str) -> Dict[str, Any]:
    """
    Look up a section ('soil' | 'market' | 'policies') for a city in the local dataset.
    Returns dict or {'status':'unavailable'} if not found.
    """
    if not city:
        return {"status": "unavailable"}
    entry = LOCAL_AGRI_DATA.get(city)
    if not isinstance(entry, dict):
        return {"status": "unavailable"}
    value = entry.get(key)
    return value if isinstance(value, dict) else {"status": "unavailable"}

def get_soil_data(location_data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    city = (location_data or {}).get("city")
    return _local_lookup(city, "soil")

def get_market_data(location_data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    city = (location_data or {}).get("city")
    return _local_lookup(city, "market")

def get_finance_policy_data(location_data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    city = (location_data or {}).get("city")
    return _local_lookup(city, "policies")
