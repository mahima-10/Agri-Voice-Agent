import sounddevice as sd
import soundfile as sf

fs = 16000
seconds = 5
print("🎤 Recording... Speak now!")
myrecording = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype='int16')
sd.wait()
sf.write('data/test1.wav', myrecording, fs)
print("✅ Saved as data/test1.wav")