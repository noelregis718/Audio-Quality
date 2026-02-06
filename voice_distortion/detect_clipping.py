"""
Voice Clipping Detection Script
Author: Noel Regis
GitHub: @noelregis718
Email: noel.regis04@gmail.com
"""

import numpy as np
import soundfile as sf
import csv
import os
from pathlib import Path
from tqdm import tqdm

# Configuration
dataset_dir = "./Test_Dataset"
csv_filename = "distortion_results.csv"

# Default thresholds are based on fundamental analysis (see voice_distortion/analysis_results/recommendations.json):
# - clip_threshold=0.999: Based on peak amplitude distribution analysis
# - min_consecutive=16: Based on psychoacoustics (~1ms at 16kHz for audibility threshold)
# - distortion_percent_threshold=0.1%: Based on clipped percentage statistics (captures 99th percentile)

def detect_clipping(audio_file, clip_threshold=0.999, min_consecutive=16, distortion_percent_threshold=0.1):
    """
    Flags an audio file for clipping distortions.
    
    Default thresholds are based on fundamental analysis of the dataset:
    - clip_threshold=0.999: Based on peak amplitude distribution (99th percentile = 1.0)
    - min_consecutive=16: Based on psychoacoustics (~1ms at 16kHz for audibility)
    - distortion_percent_threshold=0.1%: Based on clipped percentage stats (captures 99th percentile)
    
    See voice_distortion/analysis_results/recommendations.json for details.
    
    Args:
    - audio_file: Path to the audio file (e.g., 'example.wav').
    - clip_threshold: Absolute value near 1.0 to consider clipped (default: 0.999).
    - min_consecutive: Minimum consecutive clipped samples to count as a 'clipped segment' (default: 16, ~1ms at 16kHz).
    - distortion_percent_threshold: Percentage of samples in clipped segments to flag as distorted (default: 0.1%).
    
    Returns:
    - is_distorted: Boolean flag.
    - details: Dict with stats (e.g., clipped percentage, channel-specific info for stereo).
    """
    # Step 1: Load audio
    try:
        data, sample_rate = sf.read(audio_file)
    except Exception as e:
        raise ValueError(f"Error reading audio file: {e}")
    
    # Handle empty or very short files
    if data.size == 0:
        return False, {'error': 'Empty audio file', 'total_samples': 0}
    
    # Check if stereo or mono
    is_stereo = len(data.shape) > 1 and data.shape[1] > 1
    
    # Step 2: Normalize to [-1, 1]
    # For integer types, normalize by the maximum absolute value
    # For signed integers (e.g., 16-bit: -32768 to 32767), use 32768 as max
    if np.issubdtype(data.dtype, np.integer):
        if np.issubdtype(data.dtype, np.signedinteger):
            # For signed integers, max absolute value is 2^(bits-1)
            max_val = 2 ** (data.dtype.itemsize * 8 - 1)
        else:
            # For unsigned integers
            max_val = np.iinfo(data.dtype).max
        normalized = data.astype(np.float32) / max_val
    else:
        # Already floating point, should be in [-1, 1] range
        normalized = data.astype(np.float32)
    
    # Step 3: Find clipped samples
    # For stereo, check each channel separately and combine results
    if is_stereo:
        # Check clipping in each channel
        clipped_channels = []
        channel_stats = []
        total_clipped_samples = 0
        total_clipped_segments = 0
        
        for channel_idx in range(data.shape[1]):
            channel_data = normalized[:, channel_idx]
            clipped = np.abs(channel_data) >= clip_threshold
            
            # Find consecutive clipped segments
            clipped_segments = []
            current_streak = 0
            for is_clipped in clipped:
                if is_clipped:
                    current_streak += 1
                else:
                    if current_streak >= min_consecutive:
                        clipped_segments.append(current_streak)
                    current_streak = 0
            if current_streak >= min_consecutive:  # End of array
                clipped_segments.append(current_streak)
            
            channel_clipped_samples = sum(clipped_segments)
            clipped_percent = (channel_clipped_samples / len(channel_data)) * 100 if len(channel_data) > 0 else 0
            
            clipped_channels.append(clipped)
            total_clipped_samples += channel_clipped_samples
            total_clipped_segments += len(clipped_segments)
            
            channel_stats.append({
                'channel': channel_idx,
                'clipped_segments_count': len(clipped_segments),
                'total_clipped_samples': channel_clipped_samples,
                'clipped_percent': clipped_percent
            })
        
        # Combine: file is clipped if any channel is clipped
        clipped = np.any([ch for ch in clipped_channels], axis=0)
        clipped_percent = (total_clipped_samples / data.size) * 100
    else:
        # Mono audio
        clipped = np.abs(normalized) >= clip_threshold
        
        # Find consecutive clipped segments
        clipped_segments = []
        current_streak = 0
        for is_clipped in clipped:
            if is_clipped:
                current_streak += 1
            else:
                if current_streak >= min_consecutive:
                    clipped_segments.append(current_streak)
                current_streak = 0
        if current_streak >= min_consecutive:  # End of array
            clipped_segments.append(current_streak)
        
        total_clipped_samples = sum(clipped_segments)
        total_clipped_segments = len(clipped_segments)
        clipped_percent = (total_clipped_samples / len(normalized)) * 100 if len(normalized) > 0 else 0
        channel_stats = None
    
    # Step 4: Flag if above threshold
    is_distorted = clipped_percent > distortion_percent_threshold
    
    details = {
        'clipped_segments_count': total_clipped_segments,
        'total_clipped_samples': total_clipped_samples,
        'clipped_percent': clipped_percent,
        'total_samples': data.size,
        'sample_rate': int(sample_rate),
        'is_stereo': is_stereo,
        'channels': data.shape[1] if is_stereo else 1
    }
    
    if is_stereo and channel_stats:
        details['channel_stats'] = channel_stats
    
    return is_distorted, details


# Get all WAV files
wav_files = sorted(Path(dataset_dir).glob("*.wav"))
print(f"Found {len(wav_files)} WAV files to process\n")

# Prepare CSV data
csv_data = []

# Process each WAV file
for wav_file in tqdm(wav_files, desc="Processing audio files"):
    try:
        filename = wav_file.name
        
        # Detect clipping
        is_distorted, details = detect_clipping(str(wav_file))
        
        # Format channel stats for CSV (if stereo)
        channel_info = ""
        if details.get('is_stereo') and 'channel_stats' in details:
            channel_parts = []
            for ch_stat in details['channel_stats']:
                channel_parts.append(f"Ch{ch_stat['channel']}: {ch_stat['clipped_percent']:.2f}%")
            channel_info = "; ".join(channel_parts)
        
        # Add row to CSV data
        csv_data.append({
            'filename': filename,
            'is_distorted': 'YES' if is_distorted else 'NO',
            'clipped_percent': f"{details['clipped_percent']:.4f}",
            'clipped_segments_count': details['clipped_segments_count'],
            'total_clipped_samples': details['total_clipped_samples'],
            'total_samples': details['total_samples'],
            'sample_rate': details['sample_rate'],
            'is_stereo': 'YES' if details['is_stereo'] else 'NO',
            'channels': details['channels'],
            'channel_stats': channel_info
        })
        
    except Exception as e:
        print(f"\nError processing {wav_file.name}: {e}")
        # Still add row with error info
        csv_data.append({
            'filename': wav_file.name,
            'is_distorted': 'ERROR',
            'clipped_percent': 'ERROR',
            'clipped_segments_count': 'ERROR',
            'total_clipped_samples': 'ERROR',
            'total_samples': 'ERROR',
            'sample_rate': 'ERROR',
            'is_stereo': 'ERROR',
            'channels': 'ERROR',
            'channel_stats': f'ERROR: {str(e)}'
        })

# Write CSV file
csv_path = csv_filename
with open(csv_path, 'w', newline='', encoding='utf-8') as f:
    fieldnames = ['filename', 'is_distorted', 'clipped_percent', 'clipped_segments_count', 
                  'total_clipped_samples', 'total_samples', 'sample_rate', 'is_stereo', 
                  'channels', 'channel_stats']
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(csv_data)

print(f"\nCSV file saved as '{csv_path}'")
print(f"Processed {len(csv_data)} files")

# Print summary
distorted_count = sum(1 for row in csv_data if row['is_distorted'] == 'YES')
print(f"Files with distortion: {distorted_count} out of {len(csv_data)}")
