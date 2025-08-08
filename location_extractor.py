import os
import json
from base_agent import BaseAgent

def extract_location(user_query):
    """Uses an LLM to extract a location from a user's query."""
    print("🌍 Asking LLM to extract location from query...")
    
    agent = BaseAgent()
    prompt = f"""
    You are a helpful AI assistant. Your task is to extract a city name from the following user query.
    If no city is mentioned, just return the word "None".

    User query: "{user_query}"
    
    Return the city name in a single word.
    """
    
    response = agent.generate_response(prompt)
    
    location = response.strip().lower().title()
    
    if location == "None":
        print("❌ LLM did not find a location. Using a fallback location.")
        return "Bengaluru"

    return location