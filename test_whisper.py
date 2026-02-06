"""
Whisper Test Script
Author: Noel Regis
GitHub: @noelregis718
Email: noel.regis04@gmail.com
"""

import whisper

# Load the Whisper model
model = whisper.load_model("base")  # You can use 'small', 'medium', 'large' depending on your accuracy needs
# model = whisper.load_model("large")  # You can use 'small', 'medium', 'large' depending on your accuracy needs

# Load your .wav file and transcribe it
audio_path = './Test_Dataset/sample_000.wav'
result = model.transcribe(audio_path)

for key,value in result.items():
    print(f"{key} : {value}")

# print(f"Result :\n {result}")
# Print the transcribed text
print("Transcribed Text:", result['text'])

# The detected language (Whisper returns it as part of the result)
language = result['language']
print(f"Detected Language: {language}")
