import os
import wave
import json
from vosk import Model, KaldiRecognizer

model_path = "stt/model_hi"
if not os.path.exists(model_path):
    raise Exception("Hindi STT model not found at 'stt/model_hi'. Please download it from Vosk website and unzip it.")

model = Model(model_path)

def transcribe_audio(file_path):
    wf = wave.open(file_path, "rb")
    rec = KaldiRecognizer(model, wf.getframerate())
    rec.SetWords(True)

    transcript = ""
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            result = json.loads(rec.Result())
            transcript += result.get("text", "") + " "
    final_result = json.loads(rec.FinalResult())
    transcript += final_result.get("text", "")
    return transcript.strip()