# High Noise Level Detection

SNR-based noise detection for audio files using Method 2 from the plan.

## Overview

Detects high noise levels in speech audio by estimating Signal-to-Noise Ratio (SNR). Uses both SNR and signal level to distinguish genuinely noisy files from quiet ones.

## Files

- `fundamental_snr_analysis.py` - Compute SNR and signal level for all audio files
- `process_flagging.py` - Flag high noise files based on SNR thresholds
- `flag_high_noise.py` - Main flagging module with CLI support
- `flag_high_noise_standalone.py` - Standalone flagging script
- `plan.md` - Detailed implementation plan
- `fundamental_analysis.md` - Analysis methodology

## Quick Start

1. **Run fundamental analysis** (generates SNR data):
   ```bash
   python high_noise_levels/fundamental_snr_analysis.py
   ```
   Output: `snr_analysis_results.csv` with columns: `filename`, `snr_db`, `signal_level`

2. **Flag high noise files**:
   ```bash
   python high_noise_levels/process_flagging.py
   ```
   Output: `high_noise_flags.csv` with flagging results

## Thresholds

- **SNR Threshold**: 24.12 dB (25th percentile) - files below this are considered for flagging
- **Signal Level Threshold**: 10th percentile - distinguishes quiet files from noisy ones

## Flagging Logic

- **Flagged**: Low SNR (< 24.12 dB) + reasonable signal level = genuinely noisy
- **Not Flagged**: Low SNR + very low signal level = likely just quiet
- **Not Flagged**: Acceptable SNR (≥ 24.12 dB)

## Output Files

- `snr_analysis_results.csv` - SNR and signal level for each file
- `high_noise_flags.csv` - Flagging results with reasons
- `snr_distribution_histogram.png` - Visual distribution of SNR values
