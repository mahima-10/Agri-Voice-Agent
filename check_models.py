import os
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Get the API key from the environment variables
api_key = os.getenv("GOOGLE_API_KEY")

# Check if the API key is available
if not api_key:
    print("❌ GOOGLE_API_KEY not found in .env file. Please add your API key.")
else:
    # Configure the generative AI library with the API key
    genai.configure(api_key=api_key)
    
    print("Listing models that support `generateContent`:")
    try:
        # Loop through all available models
        for model in genai.list_models():
            # Check if the model supports the generateContent method
            if 'generateContent' in model.supported_generation_methods:
                print(f"✅ {model.name}")
    except Exception as e:
        print(f"❌ An error occurred while listing models: {e}")