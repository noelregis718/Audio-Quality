# Fundamental Energy Analysis Results

## Dataset Overview

- **Number of files analyzed:** 200
- **Frame length:** 1024 samples

## Dataset-Wide Statistics

### Per-File Max RMS Statistics
- **Mean:** 0.361379
- **Median:** 0.360919
- **Standard Deviation:** 0.075731

### Per-File Min RMS Statistics (Noise Floor Proxy)
- **Mean:** 0.009288
- **Median:** 0.004605

### Per-File Mean RMS Statistics
- **Mean:** 0.139279
- **Median:** 0.134438

### All RMS Frames (Combined)
- **Mean:** 0.138694
- **Median:** 0.127789
- **Standard Deviation:** 0.096407

## Suggested Thresholds

### Relative Threshold (2% of mean max RMS)
- **Value:** 0.007228
- **Logic:** Based on 2% of the average peak energy across files
- **Use case:** Adapts to each file's loudness level

### Adaptive Threshold (2x median noise floor)
- **Value:** 0.009209
- **Logic:** Based on twice the median noise floor
- **Use case:** Accounts for dataset-wide noise characteristics

## Interpretation

- **Noise Floor:** Noise floor: 0.004605
- **Variability:** Low variability: Global threshold should work well

## Recommendations

Based on the analysis:
- Recommended threshold range: **0.007228** to **0.009209**
- For conservative detection (fewer false positives): Use **0.009209**
- For sensitive detection (catch more silence): Use **0.007228**

## Generated Visualizations

The following visualizations were generated:
1. `rms_histogram_all_frames.png` - Distribution of RMS values across all frames
2. `max_rms_per_file_boxplot.png` - Box plot of max RMS per file
3. `min_rms_per_file_boxplot.png` - Box plot of noise floor (min RMS) per file
4. `max_vs_min_rms_scatter.png` - Scatter plot comparing max vs min RMS
5. `rms_cdf.png` - Cumulative distribution function of RMS values

## Notes

- RMS values are normalized to [-1, 1] range
- Thresholds are calculated as ratios of max RMS or multiples of noise floor
- Lower thresholds are more sensitive (detect more silence)
- Higher thresholds are more conservative (fewer false positives)
