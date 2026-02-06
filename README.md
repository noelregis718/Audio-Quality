# Audio Quality Verification Pipeline

**Author:** Noel Regis  
**GitHub:** [@noelregis718](https://github.com/noelregis718)  
**Email:** noel.regis04@gmail.com

Automated pipeline for detecting quality issues in audio datasets using multiple detection modules.

## Approach

**Modular Detection**: Independent modules analyze different quality aspects:
1. **Silence Detection** (`silence_detection/`): RMS-based energy analysis flags excessive silence
2. **High Noise Detection** (`high_noise_levels/`): SNR analysis identifies low signal-to-noise ratio
3. **Voice Distortion** (`voice_distortion/`): Clipping detection identifies amplitude saturation
4. **Multi-Speaker Detection** (`multi_speaker_detection/`): Speaker diarization flags multi-speaker audio
5. **Language Detection** (`generate_transcription_csv.py`): Whisper-based language identification

**Aggregation**: `generate_quality_summary.py` combines all results into a single CSV with quality scores (High/Med/Low).

## Design Choices

- **Fundamental Analysis First**: Silence and noise modules run dataset-wide analysis before flagging to set data-driven thresholds
- **Severity-Based Scoring**: Quality score considers both issue count and severity (e.g., >70% silence = Low even if single issue)
- **Independent Modules**: Each detection runs separately, allowing selective execution and easier debugging
- **CSV-Based Integration**: All modules output CSV files that are merged by filename, avoiding tight coupling

## Tradeoffs

- **Speed vs Accuracy**: Using Whisper `base` model for faster processing (vs `large` for better accuracy). [ The point in the doc of 'Corrrectness over Accuracy' was followed here]
- **Threshold Selection**: Fixed thresholds (e.g., 50% silence, SNR ≤24dB) trade specificity for simplicity . [ A different dynamic method could be taken when the variance of the dataset is high]
- **No Cross-Module Validation**: Modules don't validate each other's results (e.g., silence might be misclassified as noise)
- **Single Quality Score**: Aggregates multiple issues into one score, losing granularity

## Limitations

- **No Ground Truth Validation**: Quality scores are heuristic-based, not validated against human labels
- **Language Detection Errors**: Whisper may misidentify languages, especially for low-quality or code-switched audio
- **Threshold Sensitivity**: Quality scores depend on threshold selection; no automatic threshold optimization
- **Missing Context**: Doesn't consider audio purpose (e.g., silence acceptable in ambient recordings)

## Usage

```bash
# 1. Run individual detection modules
python silence_detection/fundamental_energy_analysis.py
python silence_detection/test_silence_detection.py
python high_noise_levels/flag_high_noise_standalone.py
python voice_distortion/detect_clipping.py
python multi_speaker_detection/flag_multi_speaker.py
python generate_transcription_csv.py

# 2. Generate quality summary
python generate_quality_summary.py
```

Output: `quality_summary.csv` with columns: File name, Detected language, Silent audio, High noise levels, Quality score
