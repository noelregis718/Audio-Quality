"""
Fundamental Energy Analysis Script
Author: Noel Regis
GitHub: @noelregis718
Email: noel.regis04@gmail.com
"""

import numpy as np
import soundfile as sf
import os
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

def compute_rms_stats(audio_file, frame_length=1024):
    """
    Compute RMS statistics for an audio file.
    
    Args:
        audio_file: Path to audio file
        frame_length: Number of samples per frame (default 1024)
    
    Returns:
        dict: Statistics including max_rms, mean_rms, min_rms, percentiles, and rms_array
    """
    # Load audio using soundfile
    audio, sample_rate = sf.read(str(audio_file))
    
    # Convert stereo to mono if needed
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    
    # Normalize audio to [-1, 1]
    audio = audio.astype(float)
    max_abs = np.max(np.abs(audio)) if np.max(np.abs(audio)) > 0 else 1
    audio = audio / max_abs
    
    # Frame and compute RMS
    num_frames = len(audio) // frame_length
    rms_values = []
    for i in range(num_frames):
        frame = audio[i * frame_length:(i + 1) * frame_length]
        rms = np.sqrt(np.mean(frame ** 2))
        rms_values.append(rms)
    
    rms_values = np.array(rms_values)
    
    return {
        'max_rms': np.max(rms_values) if len(rms_values) > 0 else 0,
        'mean_rms': np.mean(rms_values) if len(rms_values) > 0 else 0,
        'min_rms': np.min(rms_values) if len(rms_values) > 0 else 0,
        'percentiles': np.percentile(rms_values, [10, 50, 90]) if len(rms_values) > 0 else np.array([0, 0, 0]),
        'rms_array': rms_values,
        'sample_rate': sample_rate,
        'duration': len(audio) / sample_rate
    }

def analyze_dataset(audio_dir, frame_length=1024):
    """
    Analyze a dataset of audio files for fundamental energy statistics.
    
    Args:
        audio_dir: Directory containing audio files
        frame_length: Number of samples per frame
    
    Returns:
        dict: Dataset-wide statistics and per-file stats
    """
    audio_dir = Path(audio_dir)
    stats_list = []
    all_rms = []
    
    # Get all WAV files
    wav_files = sorted(list(audio_dir.glob("*.wav")))
    
    if len(wav_files) == 0:
        print(f"Error: No WAV files found in {audio_dir}")
        return None
    
    print(f"Processing {len(wav_files)} audio files...\n")
    
    # Process each file
    for file_path in tqdm(wav_files, desc="Computing RMS stats"):
        try:
            stats = compute_rms_stats(file_path, frame_length=frame_length)
            stats['filename'] = file_path.name
            stats_list.append(stats)
            all_rms.extend(stats['rms_array'])
        except Exception as e:
            print(f"\nError processing {file_path.name}: {e}")
            continue
    
    if len(stats_list) == 0:
        print("No files were successfully processed.")
        return None
    
    # Dataset-wide stats
    all_rms = np.array(all_rms)
    
    # Extract per-file metrics
    max_rms_per_file = [s['max_rms'] for s in stats_list]
    min_rms_per_file = [s['min_rms'] for s in stats_list]
    mean_rms_per_file = [s['mean_rms'] for s in stats_list]
    
    dataset_stats = {
        'num_files': len(stats_list),
        'dataset_mean_max_rms': np.mean(max_rms_per_file),
        'dataset_median_max_rms': np.median(max_rms_per_file),
        'dataset_std_max_rms': np.std(max_rms_per_file),
        'dataset_mean_min_rms': np.mean(min_rms_per_file),
        'dataset_median_min_rms': np.median(min_rms_per_file),
        'dataset_mean_mean_rms': np.mean(mean_rms_per_file),
        'dataset_median_mean_rms': np.median(mean_rms_per_file),
        'dataset_rms_std': np.std(all_rms),
        'dataset_rms_mean': np.mean(all_rms),
        'dataset_rms_median': np.median(all_rms),
        'rms_histogram': np.histogram(all_rms, bins=50),
        'per_file_stats': stats_list
    }
    
    return dataset_stats

def print_summary(dataset_stats):
    """Print a summary of the dataset statistics."""
    if dataset_stats is None:
        return
    
    print("\n" + "="*80)
    print("DATASET-WIDE STATISTICS")
    print("="*80)
    print(f"Number of files analyzed: {dataset_stats['num_files']}")
    print(f"\nPer-File Max RMS Statistics:")
    print(f"  Mean: {dataset_stats['dataset_mean_max_rms']:.6f}")
    print(f"  Median: {dataset_stats['dataset_median_max_rms']:.6f}")
    print(f"  Std Dev: {dataset_stats['dataset_std_max_rms']:.6f}")
    
    print(f"\nPer-File Min RMS Statistics (Noise Floor Proxy):")
    print(f"  Mean: {dataset_stats['dataset_mean_min_rms']:.6f}")
    print(f"  Median: {dataset_stats['dataset_median_min_rms']:.6f}")
    
    print(f"\nPer-File Mean RMS Statistics:")
    print(f"  Mean: {dataset_stats['dataset_mean_mean_rms']:.6f}")
    print(f"  Median: {dataset_stats['dataset_median_mean_rms']:.6f}")
    
    print(f"\nAll RMS Frames (Combined):")
    print(f"  Mean: {dataset_stats['dataset_rms_mean']:.6f}")
    print(f"  Median: {dataset_stats['dataset_rms_median']:.6f}")
    print(f"  Std Dev: {dataset_stats['dataset_rms_std']:.6f}")
    
    # Suggested thresholds
    suggested_threshold_relative = 0.02 * dataset_stats['dataset_mean_max_rms']
    suggested_threshold_adaptive = dataset_stats['dataset_median_min_rms'] * 2
    
    print(f"\n" + "="*80)
    print("SUGGESTED THRESHOLDS")
    print("="*80)
    print(f"Relative Threshold (2% of mean max RMS): {suggested_threshold_relative:.6f}")
    print(f"Adaptive Threshold (2x median noise floor): {suggested_threshold_adaptive:.6f}")
    print(f"\nInterpretation:")
    if dataset_stats['dataset_median_min_rms'] < 0.001:
        print("  - Low noise floor detected (<0.001): Dataset is clean, use tight threshold")
    else:
        print(f"  - Noise floor: {dataset_stats['dataset_median_min_rms']:.6f}")
    
    if dataset_stats['dataset_std_max_rms'] > 0.1:
        print("  - High variability in max RMS: Consider per-file adaptive thresholds")
    else:
        print("  - Low variability: Global threshold should work well")
    
    print("="*80 + "\n")
    
    # Print per-file stats
    print("PER-FILE STATISTICS")
    print("="*80)
    for stats in dataset_stats['per_file_stats']:
        print(f"\n{stats['filename']}:")
        print(f"  Duration: {stats['duration']:.2f}s")
        print(f"  Max RMS: {stats['max_rms']:.6f}")
        print(f"  Mean RMS: {stats['mean_rms']:.6f}")
        print(f"  Min RMS: {stats['min_rms']:.6f}")
        print(f"  Percentiles (10th, 50th, 90th): {stats['percentiles']}")

def generate_markdown_report(dataset_stats, output_dir="."):
    """Generate a markdown report with fundamental analysis results."""
    if dataset_stats is None:
        return
    
    output_dir = Path(output_dir)
    
    # Calculate suggested thresholds
    suggested_threshold_relative = 0.02 * dataset_stats['dataset_mean_max_rms']
    suggested_threshold_adaptive = dataset_stats['dataset_median_min_rms'] * 2
    
    # Determine interpretation
    noise_floor_interpretation = "Low noise floor detected (<0.001): Dataset is clean, use tight threshold" if dataset_stats['dataset_median_min_rms'] < 0.001 else f"Noise floor: {dataset_stats['dataset_median_min_rms']:.6f}"
    variability_interpretation = "High variability in max RMS: Consider per-file adaptive thresholds" if dataset_stats['dataset_std_max_rms'] > 0.1 else "Low variability: Global threshold should work well"
    
    # Generate markdown content
    md_content = f"""# Fundamental Energy Analysis Results

## Dataset Overview

- **Number of files analyzed:** {dataset_stats['num_files']}
- **Frame length:** 1024 samples

## Dataset-Wide Statistics

### Per-File Max RMS Statistics
- **Mean:** {dataset_stats['dataset_mean_max_rms']:.6f}
- **Median:** {dataset_stats['dataset_median_max_rms']:.6f}
- **Standard Deviation:** {dataset_stats['dataset_std_max_rms']:.6f}

### Per-File Min RMS Statistics (Noise Floor Proxy)
- **Mean:** {dataset_stats['dataset_mean_min_rms']:.6f}
- **Median:** {dataset_stats['dataset_median_min_rms']:.6f}

### Per-File Mean RMS Statistics
- **Mean:** {dataset_stats['dataset_mean_mean_rms']:.6f}
- **Median:** {dataset_stats['dataset_median_mean_rms']:.6f}

### All RMS Frames (Combined)
- **Mean:** {dataset_stats['dataset_rms_mean']:.6f}
- **Median:** {dataset_stats['dataset_rms_median']:.6f}
- **Standard Deviation:** {dataset_stats['dataset_rms_std']:.6f}

## Suggested Thresholds

### Relative Threshold (2% of mean max RMS)
- **Value:** {suggested_threshold_relative:.6f}
- **Logic:** Based on 2% of the average peak energy across files
- **Use case:** Adapts to each file's loudness level

### Adaptive Threshold (2x median noise floor)
- **Value:** {suggested_threshold_adaptive:.6f}
- **Logic:** Based on twice the median noise floor
- **Use case:** Accounts for dataset-wide noise characteristics

## Interpretation

- **Noise Floor:** {noise_floor_interpretation}
- **Variability:** {variability_interpretation}

## Recommendations

Based on the analysis:
- Recommended threshold range: **{min(suggested_threshold_relative, suggested_threshold_adaptive):.6f}** to **{max(suggested_threshold_relative, suggested_threshold_adaptive):.6f}**
- For conservative detection (fewer false positives): Use **{max(suggested_threshold_relative, suggested_threshold_adaptive):.6f}**
- For sensitive detection (catch more silence): Use **{min(suggested_threshold_relative, suggested_threshold_adaptive):.6f}**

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
"""
    
    # Write markdown file
    md_path = output_dir / "fundamental_analysis_results.md"
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(md_content)
    
    print(f"Saved: {md_path}")

def visualize_results(dataset_stats, output_dir="."):
    """Create visualizations of the dataset statistics."""
    if dataset_stats is None:
        return
    
    output_dir = Path(output_dir)
    
    # 1. Histogram of all RMS values
    plt.figure(figsize=(12, 6))
    hist, bins = dataset_stats['rms_histogram']
    plt.bar(bins[:-1], hist, width=np.diff(bins), edgecolor='black', alpha=0.7)
    plt.xlabel('RMS Value', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of RMS Values Across All Frames (Dataset-Wide)', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(output_dir / 'rms_histogram_all_frames.png', dpi=150)
    print(f"Saved: {output_dir / 'rms_histogram_all_frames.png'}")
    plt.close()
    
    # 2. Box plot of max RMS per file
    max_rms_per_file = [s['max_rms'] for s in dataset_stats['per_file_stats']]
    plt.figure(figsize=(10, 6))
    plt.boxplot(max_rms_per_file, vert=True)
    plt.ylabel('Max RMS', fontsize=12)
    plt.title('Distribution of Max RMS Values Per File', fontsize=14)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(output_dir / 'max_rms_per_file_boxplot.png', dpi=150)
    print(f"Saved: {output_dir / 'max_rms_per_file_boxplot.png'}")
    plt.close()
    
    # 3. Box plot of min RMS per file (noise floor)
    min_rms_per_file = [s['min_rms'] for s in dataset_stats['per_file_stats']]
    plt.figure(figsize=(10, 6))
    plt.boxplot(min_rms_per_file, vert=True)
    plt.ylabel('Min RMS (Noise Floor)', fontsize=12)
    plt.title('Distribution of Min RMS Values Per File (Noise Floor)', fontsize=14)
    plt.grid(True, alpha=0.3, axis='y')
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(output_dir / 'min_rms_per_file_boxplot.png', dpi=150)
    print(f"Saved: {output_dir / 'min_rms_per_file_boxplot.png'}")
    plt.close()
    
    # 4. Scatter plot: Max RMS vs Min RMS per file
    plt.figure(figsize=(10, 6))
    plt.scatter(max_rms_per_file, min_rms_per_file, alpha=0.6)
    plt.xlabel('Max RMS', fontsize=12)
    plt.ylabel('Min RMS (Noise Floor)', fontsize=12)
    plt.title('Max RMS vs Min RMS Per File', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(output_dir / 'max_vs_min_rms_scatter.png', dpi=150)
    print(f"Saved: {output_dir / 'max_vs_min_rms_scatter.png'}")
    plt.close()
    
    # 5. Cumulative Distribution Function (CDF) of RMS values
    all_rms = np.concatenate([s['rms_array'] for s in dataset_stats['per_file_stats']])
    sorted_rms = np.sort(all_rms)
    cdf = np.arange(1, len(sorted_rms) + 1) / len(sorted_rms)
    
    plt.figure(figsize=(10, 6))
    plt.plot(sorted_rms, cdf, linewidth=2)
    plt.xlabel('RMS Value', fontsize=12)
    plt.ylabel('Cumulative Probability', fontsize=12)
    plt.title('Cumulative Distribution Function of RMS Values', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'rms_cdf.png', dpi=150)
    print(f"Saved: {output_dir / 'rms_cdf.png'}")
    plt.close()

def main():
    """Main function to run the fundamental energy analysis."""
    dataset_dir = Path("./Test_Dataset")
    frame_length = 1024
    
    if not dataset_dir.exists():
        print(f"Error: {dataset_dir} directory not found!")
        return
    
    # Run analysis
    dataset_stats = analyze_dataset(dataset_dir, frame_length=frame_length)
    
    if dataset_stats is None:
        return
    
    # Print summary
    print_summary(dataset_stats)
    
    # Generate markdown report
    print("\nGenerating markdown report...")
    generate_markdown_report(dataset_stats, output_dir=".")
    
    # Create visualizations
    print("\nGenerating visualizations...")
    visualize_results(dataset_stats, output_dir=".")
    
    print("\nAnalysis complete!")

if __name__ == "__main__":
    main()
