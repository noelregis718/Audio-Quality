"""
Audio Duration Analysis Script
Author: Noel Regis
GitHub: @noelregis718
Email: noel.regis04@gmail.com
"""

import soundfile as sf
import os
import matplotlib.pyplot as plt
from pathlib import Path

# Directory containing the audio files
dataset_dir = "./Test_Dataset"

# Get all WAV files
wav_files = sorted(Path(dataset_dir).glob("*.wav"))

durations = []

print(f"Processing {len(wav_files)} audio files...")

# Calculate duration for each file
for wav_file in wav_files:
    try:
        data, samplerate = sf.read(str(wav_file))
        duration = len(data) / samplerate
        durations.append(duration)
        print(f"{wav_file.name}: {duration:.2f} seconds")
    except Exception as e:
        print(f"Error processing {wav_file.name}: {e}")

# Print summary statistics
if durations:
    print(f"\nSummary Statistics:")
    print(f"Total files: {len(durations)}")
    print(f"Min duration: {min(durations):.2f} seconds")
    print(f"Max duration: {max(durations):.2f} seconds")
    print(f"Mean duration: {sum(durations)/len(durations):.2f} seconds")
    print(f"Total duration: {sum(durations):.2f} seconds ({sum(durations)/60:.2f} minutes)")

    # Create histogram
    plt.figure(figsize=(10, 6))
    plt.hist(durations, bins=30, edgecolor='black', alpha=0.7)
    plt.xlabel('Duration (seconds)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Audio File Durations in Test_Dataset', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    # Add vertical line for mean
    mean_duration = sum(durations) / len(durations)
    plt.axvline(mean_duration, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_duration:.2f}s')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('duration_histogram.png', dpi=150)
    print(f"\nHistogram saved as 'duration_histogram.png'")
    plt.show()
else:
    print("No durations calculated. Check if files exist and are readable.")
