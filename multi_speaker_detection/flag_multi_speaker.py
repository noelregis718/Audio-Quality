"""
Multi-Speaker Detection Script
Author: Noel Regis
GitHub: @noelregis718
Email: noel.regis04@gmail.com
"""

import csv
import os
import random
from pathlib import Path
from tqdm import tqdm
import soundfile as sf
import numpy as np
import torch

try:
    from pyannote.audio import Pipeline
    PYANNOTE_AVAILABLE = True
except ImportError:
    PYANNOTE_AVAILABLE = False
    print("Warning: pyannote.audio not available. Install with: pip install pyannote.audio")
    print("You may also need to accept terms at: https://huggingface.co/pyannote/speaker-diarization-3.1")

try:
    from huggingface_hub import HfApi
    HF_API_AVAILABLE = True
except ImportError:
    HF_API_AVAILABLE = False

# Configuration
DATASET_DIR = "./Test_Dataset"
OUTPUT_CSV = "multi_speaker_detection/multi_speaker_flags.csv"
OUTPUT_DIR = "multi_speaker_detection"

# Multi-speaker detection thresholds (from plan)
MIN_UNIQUE_SPEAKERS = 2
MIN_SECOND_SPEAKER_SHARE = 0.15  # 15% minimum share for second speaker
MIN_TOTAL_SPEECH_DURATION = 5.0  # seconds

# Duration-based confidence thresholds (from plan)
VERY_SHORT_THRESHOLD = 2.5  # seconds - treat as low confidence
SHORT_THRESHOLD = 5.0  # seconds - lower confidence
OPTIMAL_MIN = 5.0  # seconds - optimal range starts
OPTIMAL_MAX = 10.0  # seconds - optimal range ends

# Minimum segment duration to avoid over-segmentation (from plan)
MIN_SEGMENT_DURATION = 0.5  # seconds - ignore tiny fragments


def get_hf_token():
    """Get HuggingFace token from cache or environment."""
    # Try to get token from environment variable
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if token:
        return token
    
    # Try to get token from huggingface_hub cache
    if HF_API_AVAILABLE:
        try:
            api = HfApi()
            token = api.token
            if token:
                return token
        except Exception:
            pass
    
    return None


def load_diarization_pipeline():
    """Load pyannote.audio diarization pipeline."""
    if not PYANNOTE_AVAILABLE:
        raise ImportError("pyannote.audio is not installed")
    
    print("Loading pyannote.audio diarization pipeline...")
    print("Note: First run may require HuggingFace authentication token.")
    print("Get token at: https://huggingface.co/settings/tokens")
    print("Then run: huggingface-cli login")
    
    # Get token from cache or environment
    token = get_hf_token()
    
    try:
        # Try different token parameter formats
        if token:
            # Use explicit token string
            pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                token=token
            )
        else:
            # Try with token=True (uses cached token)
            try:
                pipeline = Pipeline.from_pretrained(
                    "pyannote/speaker-diarization-3.1",
                    token=True
                )
            except (TypeError, ValueError):
                # Fallback: try without token parameter (uses cached token from huggingface-cli login)
                pipeline = Pipeline.from_pretrained(
                    "pyannote/speaker-diarization-3.1"
                )
        print("Pipeline loaded successfully!")
        return pipeline
    except Exception as e:
        error_msg = str(e)
        print(f"Error loading pipeline: {error_msg}")
        print("\nTroubleshooting:")
        print("1. Install: pip install pyannote.audio")
        print("2. Accept terms for ALL required models (see below)")
        print("3. Get token at: https://huggingface.co/settings/tokens")
        print("4. Run: huggingface-cli login")
        if "401" in error_msg or "403" in error_msg or "authentication" in error_msg.lower() or "gated" in error_msg.lower() or "restricted" in error_msg.lower():
            print("\nAuthentication/access issue detected!")
            print("The speaker-diarization pipeline requires access to multiple gated models.")
            print("You must accept terms for ALL of these models:")
            print("  1. https://huggingface.co/pyannote/speaker-diarization-3.1")
            print("  2. https://huggingface.co/pyannote/segmentation-3.0")
            print("  3. https://huggingface.co/pyannote/embedding (if needed)")
            print("\nSteps:")
            print("  - Visit each URL above and click 'Agree and access repository'")
            print("  - Make sure you're logged in with: huggingface-cli login")
            print("  - Or set HF_TOKEN environment variable with your token")
        raise


def compute_diarization_metrics(diarization_result, audio_duration):
    """
    Compute metrics from diarization output.
    
    Returns:
        dict with metrics: unique_speakers, speaker_turn_count, speaker_change_rate,
        second_speaker_share, total_speech_duration, speaker_segments
    """
    if diarization_result is None:
        return {
            'unique_speakers': 0,
            'speaker_turn_count': 0,
            'speaker_change_rate': 0.0,
            'second_speaker_share': 0.0,
            'total_speech_duration': 0.0,
            'speaker_segments': []
        }
    
    # Handle DiarizeOutput object (newer pyannote API) - extract annotation
    # Try different ways to access the annotation
    annotation = None
    
    # Method 1: Check for annotation attribute
    if hasattr(diarization_result, 'annotation'):
        annotation = diarization_result.annotation
    # Method 2: Check if it's already an Annotation (has itertracks)
    elif hasattr(diarization_result, 'itertracks'):
        annotation = diarization_result
    # Method 3: Try accessing as dict-like (some versions use this)
    elif hasattr(diarization_result, 'get'):
        annotation = diarization_result.get('annotation', diarization_result)
    # Method 4: Check __dict__ for annotation-like attributes
    elif hasattr(diarization_result, '__dict__'):
        for key in ['annotation', 'diarization', 'result']:
            if hasattr(diarization_result, key):
                attr = getattr(diarization_result, key)
                if hasattr(attr, 'itertracks'):
                    annotation = attr
                    break
    
    # If still None, try using it directly
    if annotation is None:
        annotation = diarization_result
    
    # Extract segments (pyannote returns Annotation object)
    segments = []
    try:
        if not hasattr(annotation, 'itertracks'):
            # Debug: print available attributes
            attrs = [attr for attr in dir(annotation) if not attr.startswith('_')]
            raise AttributeError(f"DiarizeOutput/Annotation object missing 'itertracks'. Available attributes: {attrs[:10]}")
        
        for segment, track, speaker in annotation.itertracks(yield_label=True):
            duration = segment.end - segment.start
            if duration >= MIN_SEGMENT_DURATION:  # Filter tiny fragments
                segments.append({
                    'start': segment.start,
                    'end': segment.end,
                    'duration': duration,
                    'speaker': speaker
                })
    except (AttributeError, TypeError) as e:
        # If itertracks doesn't work, return empty metrics
        # This might be a different API version or empty result
        return {
            'unique_speakers': 0,
            'speaker_turn_count': 0,
            'speaker_change_rate': 0.0,
            'second_speaker_share': 0.0,
            'total_speech_duration': 0.0,
            'speaker_segments': []
        }
    
    if not segments:
        return {
            'unique_speakers': 0,
            'speaker_turn_count': 0,
            'speaker_change_rate': 0.0,
            'second_speaker_share': 0.0,
            'total_speech_duration': 0.0,
            'speaker_segments': []
        }
    
    # Compute metrics
    unique_speakers = len(set(seg['speaker'] for seg in segments))
    speaker_turn_count = len(segments)
    
    # Calculate speaker durations
    speaker_durations = {}
    for seg in segments:
        speaker = seg['speaker']
        speaker_durations[speaker] = speaker_durations.get(speaker, 0.0) + seg['duration']
    
    total_speech_duration = sum(speaker_durations.values())
    
    # Calculate second speaker share
    if len(speaker_durations) >= 2:
        sorted_durations = sorted(speaker_durations.values(), reverse=True)
        second_speaker_duration = sorted_durations[1]
        second_speaker_share = second_speaker_duration / total_speech_duration if total_speech_duration > 0 else 0.0
    else:
        second_speaker_share = 0.0
    
    # Calculate speaker change rate (changes per minute)
    speaker_changes = 0
    for i in range(1, len(segments)):
        if segments[i]['speaker'] != segments[i-1]['speaker']:
            speaker_changes += 1
    
    speaker_change_rate = (speaker_changes / (total_speech_duration / 60.0)) if total_speech_duration > 0 else 0.0
    
    return {
        'unique_speakers': unique_speakers,
        'speaker_turn_count': speaker_turn_count,
        'speaker_change_rate': speaker_change_rate,
        'second_speaker_share': second_speaker_share,
        'total_speech_duration': total_speech_duration,
        'speaker_segments': segments,
        'speaker_durations': speaker_durations
    }


def determine_confidence_level(audio_duration, metrics):
    """
    Determine confidence level based on duration and metrics.
    Based on plan's duration-based thresholds.
    """
    if audio_duration < VERY_SHORT_THRESHOLD:
        return "very_low"
    elif audio_duration < SHORT_THRESHOLD:
        return "low"
    elif OPTIMAL_MIN <= audio_duration <= OPTIMAL_MAX:
        return "high"
    else:
        return "medium"


def is_multi_speaker(metrics, audio_duration, confidence_level):
    """
    Apply multi-speaker detection rule from plan:
    unique_speakers >= 2 AND second_speaker_share >= 0.15 AND total_speech_duration >= 5s
    """
    # Basic rule
    basic_rule = (
        metrics['unique_speakers'] >= MIN_UNIQUE_SPEAKERS and
        metrics['second_speaker_share'] >= MIN_SECOND_SPEAKER_SHARE and
        metrics['total_speech_duration'] >= MIN_TOTAL_SPEECH_DURATION
    )
    
    # Adjust based on confidence level
    if confidence_level == "very_low":
        # Very short files - be very conservative
        return basic_rule and metrics['unique_speakers'] >= 3  # Require 3+ speakers for very short
    elif confidence_level == "low":
        # Short files - slightly more lenient but still cautious
        return basic_rule
    else:
        # Optimal/medium range - use standard rule
        return basic_rule


def process_audio_file(pipeline, audio_path):
    """Process a single audio file and return metrics."""
    try:
        # Get audio duration and load audio
        data, samplerate = sf.read(str(audio_path))
        audio_duration = len(data) / samplerate
        
        # Skip very short files (< 2.5s) as per plan - unreliable for diarization
        if audio_duration < VERY_SHORT_THRESHOLD:
            return {
                'filename': audio_path.name,
                'duration': audio_duration,
                'unique_speakers': 0,
                'speaker_turn_count': 0,
                'speaker_change_rate': 0.0,
                'second_speaker_share': 0.0,
                'total_speech_duration': 0.0,
                'is_multi_speaker': False,
                'confidence_level': 'very_low',
                'flag_message': 'Skipped - too short for reliable diarization',
                'error': None
            }
        
        # Convert audio to format expected by pyannote (workaround for AudioDecoder issue on Windows)
        # Ensure audio is mono (single channel) and float32 dtype - pyannote expects (channel, time) format
        # Convert to float32 to match PyTorch model expectations
        if len(data.shape) == 1:
            # Mono audio - add channel dimension
            waveform = torch.from_numpy(data.astype(np.float32)).unsqueeze(0)  # Shape: (1, time)
        else:
            # Multi-channel - take first channel or convert to mono
            if data.shape[0] < data.shape[1]:
                # Channels first: (channels, samples)
                waveform = torch.from_numpy(data[0:1, :].astype(np.float32))  # Take first channel
            else:
                # Channels last: (samples, channels)
                waveform = torch.from_numpy(data[:, 0].astype(np.float32)).unsqueeze(0)  # Take first channel
        
        # Create input dictionary for pyannote pipeline
        audio_input = {
            'waveform': waveform,
            'sample_rate': samplerate
        }
        
        # Run diarization (includes VAD internally)
        diarization = pipeline(audio_input)
        
        # Compute metrics
        metrics = compute_diarization_metrics(diarization, audio_duration)
        
        # Determine confidence level
        confidence_level = determine_confidence_level(audio_duration, metrics)
        
        # Apply multi-speaker detection rule
        is_multi = is_multi_speaker(metrics, audio_duration, confidence_level)
        
        # Generate flag message
        if is_multi:
            flag_message = f"Multi-speaker detected ({metrics['unique_speakers']} speakers)"
        elif metrics['unique_speakers'] >= 2:
            flag_message = f"Multiple speakers detected but below threshold (share: {metrics['second_speaker_share']:.2%})"
        else:
            flag_message = "Single speaker"
        
        return {
            'filename': audio_path.name,
            'duration': audio_duration,
            'unique_speakers': metrics['unique_speakers'],
            'speaker_turn_count': metrics['speaker_turn_count'],
            'speaker_change_rate': metrics['speaker_change_rate'],
            'second_speaker_share': metrics['second_speaker_share'],
            'total_speech_duration': metrics['total_speech_duration'],
            'is_multi_speaker': is_multi,
            'confidence_level': confidence_level,
            'flag_message': flag_message,
            'error': None
        }
        
    except Exception as e:
        return {
            'filename': audio_path.name,
            'duration': 0.0,
            'unique_speakers': 0,
            'speaker_turn_count': 0,
            'speaker_change_rate': 0.0,
            'second_speaker_share': 0.0,
            'total_speech_duration': 0.0,
            'is_multi_speaker': False,
            'confidence_level': 'unknown',
            'flag_message': f'Error: {str(e)}',
            'error': str(e)
        }


def main():
    """Main function to process all audio files and flag multi-speaker occurrences."""
    print("="*80)
    print("MULTI-SPEAKER DETECTION FLAGGING")
    print("="*80)
    
    if not PYANNOTE_AVAILABLE:
        print("\nERROR: pyannote.audio is not installed!")
        print("Install with: pip install pyannote.audio")
        print("\nYou also need to:")
        print("1. Accept terms at: https://huggingface.co/pyannote/speaker-diarization-3.1")
        print("2. Get token at: https://huggingface.co/settings/tokens")
        print("3. Run: huggingface-cli login")
        return
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load pipeline
    try:
        pipeline = load_diarization_pipeline()
    except Exception as e:
        print(f"\nFailed to load pipeline: {e}")
        return
    
    # Get all WAV files
    dataset_path = Path(DATASET_DIR)
    if not dataset_path.exists():
        print(f"\nERROR: Dataset directory not found: {DATASET_DIR}")
        return
    
    wav_files = sorted(dataset_path.glob("*.wav"))
    if not wav_files:
        print(f"\nERROR: No WAV files found in {DATASET_DIR}")
        return
    
    # For debugging: randomly sample 10 files
    DEBUG_SAMPLE_SIZE = 201
    total_files = len(wav_files)
    if total_files > DEBUG_SAMPLE_SIZE:
        wav_files = random.sample(wav_files, DEBUG_SAMPLE_SIZE)
        print(f"\nDEBUG MODE: Randomly sampling {DEBUG_SAMPLE_SIZE} files from {total_files} total files")
    else:
        print(f"\nFound {total_files} WAV files to process")
    
    print(f"\nConfiguration:")
    print(f"  Min unique speakers: {MIN_UNIQUE_SPEAKERS}")
    print(f"  Min second speaker share: {MIN_SECOND_SPEAKER_SHARE:.0%}")
    print(f"  Min total speech duration: {MIN_TOTAL_SPEECH_DURATION}s")
    print(f"  Min segment duration: {MIN_SEGMENT_DURATION}s")
    print(f"\nProcessing {len(wav_files)} files...")
    
    # Process all files
    results = []
    for wav_file in tqdm(wav_files, desc="Processing audio files"):
        result = process_audio_file(pipeline, wav_file)
        results.append(result)
    
    # Save results to CSV
    output_path = Path(OUTPUT_CSV)
    fieldnames = [
        'filename', 'duration', 'unique_speakers', 'speaker_turn_count',
        'speaker_change_rate', 'second_speaker_share', 'total_speech_duration',
        'is_multi_speaker', 'confidence_level', 'flag_message', 'error'
    ]
    
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            # Format numeric values for CSV
            row = {
                'filename': result['filename'],
                'duration': f"{result['duration']:.2f}",
                'unique_speakers': result['unique_speakers'],
                'speaker_turn_count': result['speaker_turn_count'],
                'speaker_change_rate': f"{result['speaker_change_rate']:.2f}",
                'second_speaker_share': f"{result['second_speaker_share']:.4f}",
                'total_speech_duration': f"{result['total_speech_duration']:.2f}",
                'is_multi_speaker': 'Yes' if result['is_multi_speaker'] else 'No',
                'confidence_level': result['confidence_level'],
                'flag_message': result['flag_message'],
                'error': result['error'] or ''
            }
            writer.writerow(row)
    
    # Print summary
    print(f"\n{'='*80}")
    print("FLAGGING SUMMARY")
    print(f"{'='*80}")
    
    total_files = len(results)
    multi_speaker_files = [r for r in results if r['is_multi_speaker']]
    error_files = [r for r in results if r['error']]
    skipped_files = [r for r in results if r['confidence_level'] == 'very_low' and not r['error']]
    
    print(f"Total files processed: {total_files}")
    print(f"Files flagged as multi-speaker: {len(multi_speaker_files)} ({len(multi_speaker_files)/total_files*100:.1f}%)")
    print(f"Files with single speaker: {total_files - len(multi_speaker_files) - len(error_files)}")
    print(f"Files skipped (too short): {len(skipped_files)}")
    print(f"Files with errors: {len(error_files)}")
    print(f"\nResults saved to: {output_path}")
    print(f"{'='*80}")
    
    # List multi-speaker files
    if multi_speaker_files:
        print(f"\n{'='*80}")
        print("FILES FLAGGED AS MULTI-SPEAKER:")
        print(f"{'='*80}")
        for result in sorted(multi_speaker_files, key=lambda x: x['second_speaker_share'], reverse=True):
            print(f"  {result['filename']}: {result['unique_speakers']} speakers, "
                  f"second share: {result['second_speaker_share']:.2%}, "
                  f"confidence: {result['confidence_level']}")
        print(f"{'='*80}")
    
    # List error files
    if error_files:
        print(f"\n{'='*80}")
        print("FILES WITH ERRORS:")
        print(f"{'='*80}")
        for result in error_files:
            print(f"  {result['filename']}: {result['error']}")
        print(f"{'='*80}")
    
    print("\nFlagging complete!")


if __name__ == "__main__":
    main()
