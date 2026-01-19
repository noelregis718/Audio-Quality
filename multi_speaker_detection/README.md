# Multi-Speaker Detection

Flags audio files containing multiple speakers using speaker diarization.

## How It Works

1. **Audio Preprocessing**: Loads audio, converts to PyTorch tensor (float32, mono), skips files <2.5s
2. **Diarization**: Uses `pyannote.audio` pipeline (VAD + speaker embedding + clustering) to identify speaker segments
3. **Metrics**: Computes unique speakers, speaker turns, change rate, and second speaker share
4. **Confidence**: Assigns confidence level based on duration (very_low/low/medium/high)
5. **Detection**: Flags as multi-speaker if: `unique_speakers >= 2` AND `second_speaker_share >= 0.15` AND `total_speech_duration >= 5s`
6. **Output**: Saves results to CSV with all metrics

## Setup

1. Install: `pip install pyannote.audio`
2. Accept terms at:
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0
   - https://huggingface.co/pyannote/speaker-diarization-community-1
3. Login: `huggingface-cli login`

## Usage

```bash
python multi_speaker_detection/flag_multi_speaker.py
```

Processes all `.wav` files in `./Test_Dataset` and outputs to `multi_speaker_detection/multi_speaker_flags.csv`.

**Note**: Currently set to process 10 random files for debugging. Edit `DEBUG_SAMPLE_SIZE` in script to change.

## Output CSV

Columns: `filename`, `duration`, `unique_speakers`, `speaker_turn_count`, `speaker_change_rate`, `second_speaker_share`, `total_speech_duration`, `is_multi_speaker`, `confidence_level`, `flag_message`, `error`

## Configuration

Edit thresholds in `flag_multi_speaker.py`:
- `MIN_UNIQUE_SPEAKERS = 2`
- `MIN_SECOND_SPEAKER_SHARE = 0.15` (15%)
- `MIN_TOTAL_SPEECH_DURATION = 5.0` (seconds)
- `MIN_SEGMENT_DURATION = 0.5` (seconds, filters tiny fragments)

## Troubleshooting

- **Authentication errors**: Accept all model terms, run `huggingface-cli login`
- **Processing slow**: Normal (~1-2s per file). First run downloads models (~1GB)
- **All files show 0 speakers**: Check audio contains speech, check error column in CSV
