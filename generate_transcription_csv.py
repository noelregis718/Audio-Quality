"""
Audio Transcription and Language Detection Script
Author: Noel Regis
GitHub: @noelregis718
Email: noel.regis04@gmail.com
"""

import whisper
import soundfile as sf
import csv
import json
import os
from pathlib import Path
from tqdm import tqdm
from whisper.tokenizer import LANGUAGES

# Configuration
dataset_dir = "./Test_Dataset"
output_dir = "./test_dataset_transcription_results"
csv_filename = "transcription_results.csv"

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Load the Whisper model
print("Loading Whisper model...")
model = whisper.load_model("base")  # Using 'base' model, can change to 'medium' or 'large' for better accuracy

# Get all WAV files
wav_files = sorted(Path(dataset_dir).glob("*.wav"))
print(f"Found {len(wav_files)} WAV files to process\n")

# Prepare CSV data
csv_data = []

# Process each WAV file
for wav_file in tqdm(wav_files, desc="Processing audio files"):
    try:
        filename = wav_file.name
        
        # Get duration using soundfile
        data, samplerate = sf.read(str(wav_file))
        duration = len(data) / samplerate
        
        # Transcribe with Whisper to get language and transcription
        result = model.transcribe(str(wav_file), word_timestamps=True)
        language = result['language']
        language_name = LANGUAGES.get(language, 'unknown')
        
        # Save transcription result as JSON
        result_filename = wav_file.stem + "_transcription.json"
        result_path = os.path.join(output_dir, result_filename)
        with open(result_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        # Add row to CSV data (emotion column is empty)
        csv_data.append({
            'filename': filename,
            'language detected': language,
            'language detected name': language_name,
            'duration': f"{duration:.2f}",
            'emotion': ''
        })
        
    except Exception as e:
        print(f"\nError processing {wav_file.name}: {e}")
        # Still add row with error info
        csv_data.append({
            'filename': wav_file.name,
            'language detected': 'ERROR',
            'language detected name': 'ERROR',
            'duration': 'ERROR',
            'emotion': ''
        })

# Write CSV file
csv_path = csv_filename
with open(csv_path, 'w', newline='', encoding='utf-8') as f:
    fieldnames = ['filename', 'language detected', 'language detected name', 'duration', 'emotion']
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(csv_data)

print(f"\nCSV file saved as '{csv_path}'")
print(f"Transcription results saved in '{output_dir}' folder")
print(f"Processed {len(csv_data)} files")
