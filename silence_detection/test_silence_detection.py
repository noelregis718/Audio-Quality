"""
Silence Detection Testing Script
Author: Noel Regis
GitHub: @noelregis718
Email: noel.regis04@gmail.com
"""

import numpy as np
import soundfile as sf
import csv
from pathlib import Path
from tqdm import tqdm

def detect_silence(audio_file, frame_length=1024, hop_length=512, threshold_ratio=0.01):
    """
    Detects silence/near-silence in an audio file.
    
    Args:
        audio_file (str): Path to the audio file.
        frame_length (int): Number of samples per frame (e.g., 1024 for ~64ms at 16kHz).
        hop_length (int): Step size between frames.
        threshold_ratio (float): Silence threshold as a ratio of max RMS (e.g., 0.01 for 1%).
    
    Returns:
        dict: {'is_mostly_silent': bool, 'silent_ratio': float, 'silent_segments': list of tuples, 'total_duration': float}
    """
    # Load audio using soundfile (consistent with rest of project)
    audio, sample_rate = sf.read(str(audio_file))
    
    # Convert stereo to mono if needed
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    
    # Normalize audio to float and [-1, 1]
    audio = audio.astype(float)
    max_abs = np.max(np.abs(audio)) if np.max(np.abs(audio)) > 0 else 1
    audio = audio / max_abs
    
    # Compute RMS for each frame
    num_frames = (len(audio) - frame_length) // hop_length + 1
    rms_values = []
    for i in range(num_frames):
        frame = audio[i * hop_length : i * hop_length + frame_length]
        rms = np.sqrt(np.mean(frame ** 2))
        rms_values.append(rms)
    
    rms_values = np.array(rms_values)
    max_rms = np.max(rms_values) if np.max(rms_values) > 0 else 1
    threshold = threshold_ratio * max_rms
    
    # Identify silent frames
    silent_frames = np.where(rms_values < threshold)[0]
    
    # Group consecutive silent frames into segments (start_end times in seconds)
    silent_segments = []
    if len(silent_frames) > 0:
        start = silent_frames[0]
        for i in range(1, len(silent_frames)):
            if silent_frames[i] != silent_frames[i-1] + 1:
                end = silent_frames[i-1] + 1
                start_time = (start * hop_length) / sample_rate
                end_time = (end * hop_length + frame_length) / sample_rate
                silent_segments.append((start_time, end_time))
                start = silent_frames[i]
        # Add last segment
        end = silent_frames[-1] + 1
        start_time = (start * hop_length) / sample_rate
        end_time = (end * hop_length + frame_length) / sample_rate
        silent_segments.append((start_time, end_time))
    
    # Calculate silent ratio
    total_duration = len(audio) / sample_rate
    silent_duration = sum(end - start for start, end in silent_segments)
    silent_ratio = silent_duration / total_duration if total_duration > 0 else 0
    
    # Flag the file: e.g., if >50% silent, consider it mostly silent
    is_mostly_silent = silent_ratio > 0.5
    
    return {
        'is_mostly_silent': is_mostly_silent,
        'silent_ratio': silent_ratio,
        'silent_segments': silent_segments,
        'total_duration': total_duration,
        'silent_duration': silent_duration,
        'threshold': threshold,
        'max_rms': max_rms,
        'num_silent_frames': len(silent_frames),
        'total_frames': num_frames
    }


def verify_results(result, audio_file):
    """
    Verify that the silence detection results are logically consistent.
    
    Returns:
        tuple: (is_valid, list_of_issues)
    """
    issues = []
    
    # Check silent_ratio is between 0 and 1
    if not (0 <= result['silent_ratio'] <= 1):
        issues.append(f"Invalid silent_ratio: {result['silent_ratio']:.4f} (should be between 0 and 1)")
    
    # Check total_duration is positive
    if result['total_duration'] <= 0:
        issues.append(f"Invalid total_duration: {result['total_duration']:.4f}")
    
    # Check silent_duration doesn't exceed total_duration
    if result['silent_duration'] > result['total_duration'] * 1.01:  # Allow 1% tolerance for rounding
        issues.append(f"silent_duration ({result['silent_duration']:.4f}) exceeds total_duration ({result['total_duration']:.4f})")
    
    # Check segments are valid
    for i, (start, end) in enumerate(result['silent_segments']):
        if start < 0:
            issues.append(f"Segment {i}: start time ({start:.4f}) is negative")
        if end > result['total_duration'] * 1.01:  # Allow tolerance
            issues.append(f"Segment {i}: end time ({end:.4f}) exceeds total duration ({result['total_duration']:.4f})")
        if start >= end:
            issues.append(f"Segment {i}: start time ({start:.4f}) >= end time ({end:.4f})")
    
    # Check is_mostly_silent flag matches ratio
    if result['silent_ratio'] > 0.5 and not result['is_mostly_silent']:
        issues.append(f"silent_ratio ({result['silent_ratio']:.4f}) > 0.5 but is_mostly_silent is False")
    if result['silent_ratio'] <= 0.5 and result['is_mostly_silent']:
        issues.append(f"silent_ratio ({result['silent_ratio']:.4f}) <= 0.5 but is_mostly_silent is True")
    
    # Check threshold is reasonable
    if result['threshold'] <= 0:
        issues.append(f"Invalid threshold: {result['threshold']:.6f}")
    if result['threshold'] > result['max_rms']:
        issues.append(f"threshold ({result['threshold']:.6f}) > max_rms ({result['max_rms']:.6f})")
    
    return len(issues) == 0, issues


def print_results(audio_file, result, is_valid, issues):
    """Print formatted results for manual inspection."""
    print("\n" + "="*80)
    print(f"File: {audio_file.name}")
    print("="*80)
    print(f"Total Duration: {result['total_duration']:.4f} seconds")
    print(f"Sample Rate: {sf.read(str(audio_file), stop=0)[1]} Hz")
    print(f"Max RMS: {result['max_rms']:.6f}")
    print(f"Threshold (RMS): {result['threshold']:.6f} ({result['threshold']/result['max_rms']*100:.2f}% of max)")
    print(f"Total Frames: {result['total_frames']}")
    print(f"Silent Frames: {result['num_silent_frames']} ({result['num_silent_frames']/result['total_frames']*100:.2f}%)")
    print(f"\nSilence Statistics:")
    print(f"  Silent Duration: {result['silent_duration']:.4f} seconds")
    print(f"  Silent Ratio: {result['silent_ratio']:.4f} ({result['silent_ratio']*100:.2f}%)")
    print(f"  Is Mostly Silent (>50%): {result['is_mostly_silent']}")
    print(f"\nSilent Segments ({len(result['silent_segments'])} total):")
    if result['silent_segments']:
        for i, (start, end) in enumerate(result['silent_segments'][:10], 1):  # Show first 10
            print(f"  {i}. [{start:.4f}s - {end:.4f}s] (duration: {end-start:.4f}s)")
        if len(result['silent_segments']) > 10:
            print(f"  ... and {len(result['silent_segments']) - 10} more segments")
    else:
        print("  No silent segments detected")
    
    print(f"\nVerification: {'PASSED' if is_valid else 'FAILED'}")
    if issues:
        print(f"Issues found:")
        for issue in issues:
            print(f"  - {issue}")
    print("="*80)


def process_threshold(dataset_dir, wav_files, threshold_ratio):
    """Process all audio files with a specific threshold ratio and return CSV data."""
    csv_data = []
    all_valid = True
    
    # Process each audio file
    for audio_file in tqdm(wav_files, desc=f"Processing with threshold {threshold_ratio:.3f}"):
        try:
            # Run silence detection with specified threshold
            result = detect_silence(audio_file, threshold_ratio=threshold_ratio)
            
            # Verify results
            is_valid, issues = verify_results(result, audio_file)
            
            if not is_valid:
                all_valid = False
                print(f"\nWarning: Validation issues for {audio_file.name}: {issues}")
            
            # Prepare CSV row data
            csv_data.append({
                'filename': audio_file.name,
                'duration': f"{result['total_duration']:.4f}",
                'silent_duration': f"{result['silent_duration']:.4f}",
                'silent_ratio': f"{result['silent_ratio']:.4f}",
                'silent_ratio_percent': f"{result['silent_ratio']*100:.2f}",
                'is_mostly_silent': 'Yes' if result['is_mostly_silent'] else 'No',
                'num_silent_segments': len(result['silent_segments']),
                'max_rms': f"{result['max_rms']:.6f}",
                'threshold_rms': f"{result['threshold']:.6f}",
                'threshold_percent': f"{result['threshold']/result['max_rms']*100:.2f}",
                'num_silent_frames': result['num_silent_frames'],
                'total_frames': result['total_frames'] if result['total_frames'] > 0 else 0,
                'validation_status': 'PASS' if is_valid else 'FAIL'
            })
            
        except Exception as e:
            print(f"\nError processing {audio_file.name}: {e}")
            # Still add row with error info
            csv_data.append({
                'filename': audio_file.name,
                'duration': 'ERROR',
                'silent_duration': 'ERROR',
                'silent_ratio': 'ERROR',
                'silent_ratio_percent': 'ERROR',
                'is_mostly_silent': 'ERROR',
                'num_silent_segments': 'ERROR',
                'max_rms': 'ERROR',
                'threshold_rms': 'ERROR',
                'threshold_percent': 'ERROR',
                'num_silent_frames': 'ERROR',
                'total_frames': 'ERROR',
                'validation_status': 'ERROR'
            })
            all_valid = False
    
    return csv_data, all_valid


def main():
    """Process all audio files in Test_Dataset and create multiple CSVs with different threshold ratios."""
    dataset_dir = Path("./Test_Dataset")
    
    if not dataset_dir.exists():
        print(f"Error: {dataset_dir} directory not found!")
        return
    
    # Get all WAV files
    wav_files = sorted(list(dataset_dir.glob("*.wav")))
    
    if len(wav_files) == 0:
        print(f"Error: No WAV files found in {dataset_dir}")
        return
    
    print(f"Processing {len(wav_files)} audio files for silence detection with multiple thresholds...\n")
    
    # Define threshold ratios: start at 0.009, increment by 0.005 until 0.018
    threshold_ratios = []
    current = 0.009
    while current <= 0.018:
        threshold_ratios.append(current)
        current += 0.005
        # Round to avoid floating point precision issues
        current = round(current, 3)
    
    # Ensure 0.018 is included if it wasn't already
    if 0.018 not in threshold_ratios:
        threshold_ratios.append(0.018)
        threshold_ratios.sort()
    
    print(f"Threshold ratios to process: {threshold_ratios}\n")
    
    fieldnames = [
        'filename',
        'duration',
        'silent_duration',
        'silent_ratio',
        'silent_ratio_percent',
        'is_mostly_silent',
        'num_silent_segments',
        'max_rms',
        'threshold_rms',
        'threshold_percent',
        'num_silent_frames',
        'total_frames',
        'validation_status'
    ]
    
    # Process each threshold ratio
    for threshold_ratio in threshold_ratios:
        print(f"\n{'='*80}")
        print(f"Processing with threshold ratio: {threshold_ratio:.3f}")
        print(f"{'='*80}")
        
        # Process files with this threshold
        csv_data, all_valid = process_threshold(dataset_dir, wav_files, threshold_ratio)
        
        # Write CSV file
        csv_filename = f"silence_detection_results_{threshold_ratio:.3f}.csv"
        csv_path = csv_filename
        
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_data)
        
        # Print summary statistics for this threshold
        successful_results = [r for r in csv_data if r['validation_status'] != 'ERROR' and r['silent_ratio'] != 'ERROR']
        
        if successful_results:
            silent_ratios = [float(r['silent_ratio']) for r in successful_results]
            mostly_silent_count = sum(1 for r in successful_results if r['is_mostly_silent'] == 'Yes')
            
            print(f"\nSUMMARY for threshold {threshold_ratio:.3f}")
            print(f"{'='*80}")
            print(f"Total files processed: {len(csv_data)}")
            print(f"Successful analyses: {len(successful_results)}")
            print(f"Files with errors: {len(csv_data) - len(successful_results)}")
            print(f"\nSilence Statistics:")
            print(f"  Files mostly silent (>50%): {mostly_silent_count}")
            print(f"  Average silent ratio: {np.mean(silent_ratios)*100:.2f}%")
            print(f"  Min silent ratio: {np.min(silent_ratios)*100:.2f}%")
            print(f"  Max silent ratio: {np.max(silent_ratios)*100:.2f}%")
            print(f"  Median silent ratio: {np.median(silent_ratios)*100:.2f}%")
            print(f"\nValidation: {'ALL TESTS PASSED' if all_valid else 'SOME TESTS FAILED'}")
        
        print(f"\nCSV file saved as '{csv_path}'")
        print(f"{'='*80}")
    
    print(f"\n{'='*80}")
    print("ALL THRESHOLDS PROCESSED")
    print(f"{'='*80}")
    print(f"Generated {len(threshold_ratios)} CSV files:")
    for threshold_ratio in threshold_ratios:
        print(f"  - silence_detection_results_{threshold_ratio:.3f}.csv")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()