from gtts import gTTS
import os

def text_to_speech(text, lang='hi', output_file="response.mp3", output_dir="data"):
    """
    Converts text to speech using gTTS and saves it to a file.
    """
    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Construct the full file path by joining the directory and filename
    filepath = os.path.join(output_dir, output_file)
    
    print("Generating audio response...")
    try:
        tts = gTTS(text=text, lang=lang, slow=False)
        tts.save(filepath)
        print(f"✅ Audio saved: {filepath}")
        return filepath
    except Exception as e:
        print(f"❌ TTS Error: {e}")
        return None