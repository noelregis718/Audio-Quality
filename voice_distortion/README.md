# Voice Distortion Detection

Automated detection of clipping distortion in audio files using signal analysis and psychoacoustic principles.

## Overview

This module detects clipping distortion (where signal peaks hit maximum amplitude, causing flattening and audible distortion) by analyzing audio samples for values that reach or exceed the format's maximum dynamic range.

## Quick Start

### Detect Clipping in Dataset

```bash
python voice_distortion/detect_clipping.py
```

This processes all WAV files in `./Test_Dataset` and outputs results to `distortion_results.csv`.

### Detect Clipping for a Single File

```python
from voice_distortion.detect_clipping import detect_clipping

is_distorted, details = detect_clipping('path/to/audio.wav')
if is_distorted:
    print(f"File has {details['clipped_percent']:.2f}% clipping")
```

## Default Thresholds

The detection uses evidence-based defaults from fundamental analysis:

- **`clip_threshold=0.999`**: Peak amplitude threshold (based on dataset distribution)
- **`min_consecutive=16`**: Minimum consecutive clipped samples (~1ms at 16kHz for audibility)
- **`distortion_percent_threshold=0.1%`**: Overall clipping percentage to flag as distorted

See `analysis_results/recommendations.json` for detailed statistics and rationale.

## Files

- **`detect_clipping.py`**: Main detection script - processes dataset and generates CSV results
- **`fundamental_analysis.py`**: Analysis tool for determining optimal thresholds
- **`plan.md`**: Detailed implementation guide and methodology
- **`fundamental_analysis.md`**: Methodology for threshold optimization
- **`analysis_results/`**: Analysis outputs including recommendations, visualizations, and sweep results

## Running Fundamental Analysis

To analyze your dataset and optimize thresholds:

```bash
python voice_distortion/fundamental_analysis.py
```

This generates:
- Peak amplitude distribution analysis
- Parametric sweep across threshold combinations
- Statistical recommendations
- Visualization plots

Results are saved to `analysis_results/`.

## Output Format

The detection script generates a CSV with columns:
- `filename`: Audio file name
- `is_distorted`: YES/NO flag
- `clipped_percent`: Percentage of clipped samples
- `clipped_segments_count`: Number of clipped segments
- `total_clipped_samples`: Total clipped samples
- `sample_rate`, `is_stereo`, `channels`: Audio metadata
- `channel_stats`: Per-channel statistics (for stereo files)

## Technical Details

- Uses `soundfile` for audio I/O (consistent with project standards)
- Handles both mono and stereo files
- Normalizes integer samples to [-1, 1] range
- Detects consecutive clipped segments (not isolated peaks)
- Based on psychoacoustic research (1ms minimum for audibility)

## Dependencies

- `numpy`
- `soundfile`
- `tqdm` (for progress bars)
- `matplotlib` (for analysis visualizations)
