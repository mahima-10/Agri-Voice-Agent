# server.py
import os
import tempfile
import traceback
import time

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Body
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from pydub import AudioSegment
from googletrans import Translator

from stt.transcribe import transcribe_audio
from nlu.classify_intent import classify_intent, extract_city_from_query, is_confirmation_query
from data_retriever import (
    get_location_data,
    get_weather_data,
    get_soil_data,
    get_market_data,
    get_finance_policy_data,
)
from weather_agent import WeatherAgent
from soil_agent import SoilAgent
from market_agent import MarketAgent
from fallback_agent import FallbackAgent
from human_in_the_loop_agent import HumanInTheLoopAgent, check_confidence_score
from tts_engine import text_to_speech
from utils import strip_markdown

# Initialize FastAPI app
app = FastAPI(title="Agri-Voice Agent")

# Initialize Translator
translator = Translator()

# Simple in-memory session to store location. 
# In a real app, this would use a database or user session.
user_location = {"city": None, "lat": None, "lon": None}

# Create a 'data' directory for static files and mount it
os.makedirs("data", exist_ok=True)
app.mount("/data", StaticFiles(directory="data"), name="data")

# Handle favicon requests
@app.get("/favicon.ico")
def favicon():
    if os.path.exists("favicon.ico"):
        return FileResponse("favicon.ico")
    raise HTTPException(status_code=404, detail="favicon.ico not found")

# Add CORS middleware to allow requests from the browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods (GET, POST, etc.)
    allow_headers=["*"],  # Allows all headers
)

# Serve the main HTML page
@app.get("/")
def read_root():
    try:
        with open("index.html", "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="index.html not found")

# Health check endpoint
@app.get("/api/health")
def health():
    return {"ok": True}

# A utility endpoint for Text-to-Speech
@app.post("/api/tts")
def tts_api(payload: dict = Body(...)):
    text = (payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")
    filename = f"response_{int(time.time()*1000)}.mp3"
    out = text_to_speech(strip_markdown(text), output_file=filename)
    if not out:
        raise HTTPException(status_code=500, detail="TTS failed")
    return {"audio_file": f"/data/{filename}"}

# Main endpoint to process the voice query
@app.post("/process-query")
async def process_query(
    lat: float = Form(...),
    lon: float = Form(...),
    audio_file: UploadFile = File(...),
):
    """
    Accepts mic audio + GPS, converts to 16 kHz mono WAV for Vosk,
    transcribes, routes to agents, generates TTS with unique name.
    """
    global user_location
    
    suffix = os.path.splitext(audio_file.filename)[1] or ".webm"
    temp_in_path = None
    temp_wav_path = None

    try:
        # 1) Save upload to a temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
            temp_in_path = tmp_in.name
            tmp_in.write(await audio_file.read())
        print(f"⬇️  Saved upload to {temp_in_path}")

        # 2) Convert to 16kHz mono WAV for Vosk
        temp_wav_path = temp_in_path + ".wav"
        AudioSegment.from_file(temp_in_path).set_frame_rate(16000).set_channels(1).export(
            temp_wav_path, format="wav"
        )
        print(f"🎛️  Converted to WAV {temp_wav_path}")

        # 3) Transcribe the audio
        hindi_transcript = transcribe_audio(temp_wav_path)
        print(f"📝 Hindi Transcript: {hindi_transcript}")
        if not hindi_transcript:
            raise HTTPException(status_code=400, detail="Empty transcript")
        
        # Translate to English for processing
        english_transcript = translator.translate(hindi_transcript, src='hi', dest='en').text
        print(f"📝 English Transcript: {english_transcript}")

        # Determine user's location, prioritizing saved location, then query, then GPS
        location_data = None
        query_city = extract_city_from_query(hindi_transcript)
        intent = classify_intent(hindi_transcript)
        reply_en = ""

        # Location Handling Logic
        if intent == "location_confirmation":
            if user_location.get("city") and user_location.get("lat") is not None:
                reply_en = f"Okay, I will use {user_location['city']} for your queries. How can I help you?"
                location_data = user_location
            else:
                location_data = get_location_data(lat=lat, lon=lon)
                user_location.update(location_data)
                reply_en = f"Okay, I have set your location to {user_location['city']}. How can I help you?"
        elif intent == "location_change":
            if query_city:
                location_data = get_location_data(city=query_city)
                if location_data:
                    user_location.update(location_data)
                    reply_en = f"Okay, I have set your location to {location_data['city']}. How can I help you?"
                else:
                    reply_en = f"Sorry, I could not find information for {query_city}. Please try a different city."
            else:
                reply_en = "Please tell me the name of the city you would like to use."
        elif user_location.get("city"):
            location_data = user_location
            print(f"🌍 Location from session: {location_data}")
        else:
            # First time user, no session location set
            location_data = get_location_data(lat=lat, lon=lon)
            user_location.update(location_data)
            reply_en = f"Hello! Your current location is {location_data['city']}. Should I use this location for your questions, or would you like to provide a different city?"
            print(f"🌍 Location from GPS: {location_data}")
        
        # If no reply_en was set in the location logic, proceed to intent routing
        if not reply_en and location_data:
            print(f"🎯 Detected Intent: {intent}")
            if intent == "weather_forecast":
                weather_data = get_weather_data(location_data)
                reply_en = WeatherAgent().get_advice(english_transcript, weather_data)

            elif intent in ("irrigation_advice", "soil_health"):
                soil_data = get_soil_data(location_data)
                if soil_data.get("status") == "unavailable":
                    reply_en = FallbackAgent().get_advice(english_transcript, location_data.get("city", ""))
                else:
                    reply_en = SoilAgent().get_advice(english_transcript, soil_data)

            elif intent in ("market_and_finance", "policy_info"):
                market_data = get_market_data(location_data)
                policy_data = get_finance_policy_data(location_data)
                if market_data.get("status") == "unavailable" or policy_data.get("status") == "unavailable":
                    reply_en = FallbackAgent().get_advice(english_transcript, location_data.get("city", ""))
                else:
                    reply_en = MarketAgent().get_advice(english_transcript, market_data, policy_data)

            else:
                print("❓ Intent unknown → Fallback message")
                reply_en = "Hello farmer, I could not understand your question. Could you please repeat it more clearly?"

        # 6) Human-in-the-loop escalation
        print("ℹ️ Skipping Human-in-the-loop check to allow direct LLM response.")

        # Translate the English reply back to Hindi
        reply_hi = translator.translate(reply_en, src='en', dest='hi').text
        print(f"🤖 Hindi Response: {reply_hi}")

        # 7) Text-to-speech with a unique filename
        audio_file_name = f"response_{int(time.time()*1000)}.mp3"
        if reply_hi:
            clean_hi = strip_markdown(reply_hi)
            out = text_to_speech(clean_hi, output_file=audio_file_name)
            if not out:
                print("⚠️  TTS failed; continuing without audio")

        # 8) Return the response
        return JSONResponse(
            content={
                "status": "success",
                "response_text": reply_hi,
                "audio_file": f"/data/{audio_file_name}",
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print("💥 Error in /process-query:", e)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        for p in (temp_in_path, temp_wav_path):
            if p and os.path.exists(p):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except Exception:
                        pass

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)