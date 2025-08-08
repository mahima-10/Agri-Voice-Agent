import os
from dotenv import load_dotenv
from stt.transcribe import transcribe_audio
from nlu.classify_intent import classify_intent
from data_retriever import get_location_data, get_weather_data, get_soil_data, get_market_data, get_finance_policy_data
from weather_agent import WeatherAgent
from soil_agent import SoilAgent
from market_agent import MarketAgent
from tts_engine import text_to_speech
from utils import strip_markdown # New import for the utility function

load_dotenv()

if __name__ == "__main__":
    print("🎙️ Starting Agri-Voice Agent...")
    
    # Step 0: Get the user's location (simulated for now)
    location_data = get_location_data()
    print(f"🌍 Using simulated location: {location_data['city']}")

    # Step 1: Transcribe voice message
    audio_file_path = "data/test1.wav"
    if not os.path.exists(audio_file_path):
        print("❌ Audio file not found. Please run record.py first.")
    else:
        transcript = transcribe_audio(audio_file_path)
        print("📝 Transcript:", transcript)

        # Step 2: Classify the user's intent
        intent = classify_intent(transcript)
        print("🎯 Detected Intent:", intent)

        reply = ""
        # Step 3: Route to the correct specialized agent and retrieve data
        if intent == "weather_forecast":
            weather_data = get_weather_data(location_data)
            print("🔍 Fetched Data (simulated):", weather_data)
            agent = WeatherAgent()
            reply = agent.get_advice(transcript, weather_data)
        
        elif intent == "irrigation_advice" or intent == "soil_health":
            soil_data = get_soil_data(location_data)
            print("🔍 Fetched Data (simulated):", soil_data)
            agent = SoilAgent()
            reply = agent.get_advice(transcript, soil_data)

        elif intent == "market_and_finance" or intent == "policy_info":
            market_data = get_market_data()
            policy_data = get_finance_policy_data()
            print("🔍 Fetched Data (simulated): Market:", market_data, "Policy:", policy_data)
            agent = MarketAgent()
            reply = agent.get_advice(transcript, market_data, policy_data)
        
        else:
            # Fallback for unknown intent
            reply = "नमस्ते किसान भाई, मुझे आपका सवाल समझ नहीं आया। क्या आप फिर से पूछ सकते हैं?"

        print("🤖 LLM Response:", reply)

        # Step 4: Convert LLM response to speech after stripping markdown
        if reply:
            clean_reply = strip_markdown(reply) # Clean the markdown
            text_to_speech(clean_reply)