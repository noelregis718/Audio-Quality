"""
Soundfile Test Script
Author: Noel Regis
GitHub: @noelregis718
Email: noel.regis04@gmail.com
"""

import soundfile as sf

audio_path = "./sample_000.wav"
data, samplerate = sf.read(audio_path)
print(f"data: {data} | samplerate : {samplerate}")
duration = len(data) / samplerate
print(f"Duration : {duration} seconds")
