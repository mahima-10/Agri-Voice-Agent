from nlu.classify_intent import classify_intent

# Manually provide the transcribed text
test_transcript = "मुझे फसल के लिए लोन चाहिए"

# Classify the intent
intent = classify_intent(test_transcript)

print(f"Test Transcript: '{test_transcript}'")
print(f"Detected Intent: {intent}")