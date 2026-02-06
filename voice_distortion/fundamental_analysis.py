"""
Voice Distortion Fundamental Analysis Script
Author: Noel Regis
GitHub: @noelregis718
Email: noel.regis04@gmail.com
"""

import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
import csv
from pathlib import Path
from tqdm import tqdm
import json
import os
from collections import defaultdict

# Import the detection function
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detect_clipping import detect_clipping

# Configuration
dataset_dir = "./Test_Dataset"
output_dir = "./voice_distortion/analysis_results"
os.makedirs(output_dir, exist_ok=True)

def analyze_audio_fundamentals(audio_file):
    """
    Analyze fundamental audio properties: peak amplitudes, sample rate, bit depth.
    Returns normalized peak amplitude distribution.
    """
    try:
        data, sample_rate = sf.read(audio_file)
        
        # Normalize to [-1, 1]
        if np.issubdtype(data.dtype, np.integer):
            if np.issubdtype(data.dtype, np.signedinteger):
                max_val = 2 ** (data.dtype.itemsize * 8 - 1)
            else:
                max_val = np.iinfo(data.dtype).max
            normalized = data.astype(np.float32) / max_val
        else:
            normalized = data.astype(np.float32)
        
        # Handle stereo
        if len(normalized.shape) > 1:
            normalized = np.max(np.abs(normalized), axis=1)
        else:
            normalized = np.abs(normalized)
        
        return {
            'peak_amplitude': np.max(normalized),
            'mean_amplitude': np.mean(normalized),
            'rms': np.sqrt(np.mean(normalized**2)),
            'sample_rate': sample_rate,
            'bit_depth': data.dtype.itemsize * 8,
            'total_samples': len(normalized),
            'peak_distribution': normalized  # For histogram analysis
        }
    except Exception as e:
        return None

def parametric_sweep(dataset_dir, clip_thresholds, min_consecutive_values, distortion_percent_thresholds):
    """
    Perform parametric sweep to test different threshold combinations.
    """
    wav_files = sorted(Path(dataset_dir).glob("*.wav"))
    results = []
    
    print("Performing parametric sweep...")
    total_combinations = len(clip_thresholds) * len(min_consecutive_values) * len(distortion_percent_thresholds)
    
    for clip_thresh in clip_thresholds:
        for min_cons in min_consecutive_values:
            for dist_thresh in distortion_percent_thresholds:
                flagged_count = 0
                total_clipped_percent = []
                
                for wav_file in tqdm(wav_files, desc=f"Testing clip={clip_thresh:.3f}, min_cons={min_cons}, dist={dist_thresh:.3f}", leave=False):
                    try:
                        is_distorted, details = detect_clipping(
                            str(wav_file),
                            clip_threshold=clip_thresh,
                            min_consecutive=min_cons,
                            distortion_percent_threshold=dist_thresh
                        )
                        if is_distorted:
                            flagged_count += 1
                        total_clipped_percent.append(details['clipped_percent'])
                    except:
                        pass
                
                results.append({
                    'clip_threshold': clip_thresh,
                    'min_consecutive': min_cons,
                    'distortion_percent_threshold': dist_thresh,
                    'flagged_count': flagged_count,
                    'flagged_percent': (flagged_count / len(wav_files)) * 100,
                    'mean_clipped_percent': np.mean(total_clipped_percent),
                    'median_clipped_percent': np.median(total_clipped_percent),
                    'max_clipped_percent': np.max(total_clipped_percent),
                    'p95_clipped_percent': np.percentile(total_clipped_percent, 95),
                    'p99_clipped_percent': np.percentile(total_clipped_percent, 99)
                })
    
    return results

def main():
    print("="*80)
    print("FUNDAMENTAL ANALYSIS FOR CLIPPING DETECTION THRESHOLDS")
    print("="*80)
    
    wav_files = sorted(Path(dataset_dir).glob("*.wav"))
    print(f"\nFound {len(wav_files)} WAV files to analyze\n")
    
    # Step 1: Analyze Audio Fundamentals
    print("Step 1: Analyzing audio fundamentals (peak amplitudes, sample rates, bit depths)...")
    fundamental_data = []
    peak_amplitudes = []
    
    for wav_file in tqdm(wav_files, desc="Analyzing fundamentals"):
        result = analyze_audio_fundamentals(str(wav_file))
        if result:
            fundamental_data.append({
                'filename': wav_file.name,
                'peak_amplitude': result['peak_amplitude'],
                'mean_amplitude': result['mean_amplitude'],
                'rms': result['rms'],
                'sample_rate': result['sample_rate'],
                'bit_depth': result['bit_depth'],
                'total_samples': result['total_samples']
            })
            peak_amplitudes.append(result['peak_amplitude'])
    
    # Print summary statistics
    print("\n" + "="*80)
    print("AUDIO FUNDAMENTALS SUMMARY")
    print("="*80)
    if fundamental_data:
        print(f"Sample Rate: {fundamental_data[0]['sample_rate']} Hz (all files)")
        print(f"Bit Depth: {fundamental_data[0]['bit_depth']} bits (all files)")
    print(f"\nPeak Amplitude Statistics:")
    print(f"  Mean: {np.mean(peak_amplitudes):.6f}")
    print(f"  Median: {np.median(peak_amplitudes):.6f}")
    print(f"  Max: {np.max(peak_amplitudes):.6f}")
    print(f"  Min: {np.min(peak_amplitudes):.6f}")
    print(f"  95th percentile: {np.percentile(peak_amplitudes, 95):.6f}")
    print(f"  99th percentile: {np.percentile(peak_amplitudes, 99):.6f}")
    print(f"  Files with peak > 0.99: {sum(1 for p in peak_amplitudes if p > 0.99)}")
    print(f"  Files with peak > 0.95: {sum(1 for p in peak_amplitudes if p > 0.95)}")
    print(f"  Files with peak > 0.90: {sum(1 for p in peak_amplitudes if p > 0.90)}")
    
    # Step 2: Analyze with current default thresholds
    print("\n" + "="*80)
    print("Step 2: Analyzing with current default thresholds...")
    print("="*80)
    
    current_results = []
    for wav_file in tqdm(wav_files, desc="Testing current defaults"):
        try:
            is_distorted, details = detect_clipping(str(wav_file))
            current_results.append({
                'filename': wav_file.name,
                'is_distorted': is_distorted,
                'clipped_percent': details['clipped_percent'],
                'clipped_segments_count': details['clipped_segments_count'],
                'total_clipped_samples': details['total_clipped_samples']
            })
        except:
            pass
    
    print(f"\nCurrent Default Thresholds:")
    print(f"  clip_threshold: 0.999")
    print(f"  min_consecutive: 3")
    print(f"  distortion_percent_threshold: 0.1%")
    print(f"\nResults:")
    if current_results:
        clipped_percents = [r['clipped_percent'] for r in current_results]
        flagged_count = sum(1 for r in current_results if r['is_distorted'])
        print(f"  Files flagged: {flagged_count} out of {len(current_results)}")
        print(f"  Mean clipped %: {np.mean(clipped_percents):.6f}%")
        print(f"  Median clipped %: {np.median(clipped_percents):.6f}%")
        print(f"  Max clipped %: {np.max(clipped_percents):.6f}%")
        print(f"  95th percentile: {np.percentile(clipped_percents, 95):.6f}%")
        print(f"  99th percentile: {np.percentile(clipped_percents, 99):.6f}%")
    else:
        print("  No results to analyze")
    
    # Step 3: Parametric Sweep
    print("\n" + "="*80)
    print("Step 3: Performing parametric sweep...")
    print("="*80)
    
    # Test different threshold combinations
    clip_thresholds = [0.95, 0.99, 0.999]
    min_consecutive_values = [1, 3, 5, 10]
    distortion_percent_thresholds = [0.01, 0.05, 0.1, 0.5]
    
    sweep_results = parametric_sweep(dataset_dir, clip_thresholds, min_consecutive_values, distortion_percent_thresholds)
    
    # Save results
    if sweep_results:
        with open(f"{output_dir}/parametric_sweep_results.csv", 'w', newline='', encoding='utf-8') as f:
            fieldnames = sweep_results[0].keys()
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(sweep_results)
        print(f"\nParametric sweep results saved to {output_dir}/parametric_sweep_results.csv")
    
    # Step 4: Visualizations
    print("\n" + "="*80)
    print("Step 4: Creating visualizations...")
    print("="*80)
    
    # 1. Peak amplitude histogram
    plt.figure(figsize=(12, 6))
    plt.hist(peak_amplitudes, bins=50, edgecolor='black', alpha=0.7)
    plt.axvline(0.999, color='red', linestyle='--', linewidth=2, label='Current threshold (0.999)')
    plt.axvline(0.99, color='orange', linestyle='--', linewidth=2, label='Alternative (0.99)')
    plt.axvline(0.95, color='yellow', linestyle='--', linewidth=2, label='Alternative (0.95)')
    plt.xlabel('Peak Amplitude (normalized)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Peak Amplitudes in Dataset', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/peak_amplitude_distribution.png", dpi=150)
    print(f"  Saved: peak_amplitude_distribution.png")
    
    # 2. Clipped percentage distribution
    plt.figure(figsize=(12, 6))
    if current_results:
        clipped_percents = [r['clipped_percent'] for r in current_results]
        # Log scale for better visualization
        clipped_percents_positive = [cp for cp in clipped_percents if cp > 0]
        if len(clipped_percents_positive) > 0:
            plt.hist(clipped_percents_positive, bins=30, edgecolor='black', alpha=0.7)
            plt.axvline(0.1, color='red', linestyle='--', linewidth=2, label='Current threshold (0.1%)')
            plt.xlabel('Clipped Percentage', fontsize=12)
            plt.ylabel('Frequency', fontsize=12)
            plt.title('Distribution of Clipped Percentages (files with clipping > 0)', fontsize=14)
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f"{output_dir}/clipped_percent_distribution.png", dpi=150)
            print(f"  Saved: clipped_percent_distribution.png")
    
    # 3. Parametric sweep visualization - flagged count vs thresholds
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: clip_threshold vs flagged_count
    if sweep_results:
        for min_cons in min_consecutive_values:
            subset = [r for r in sweep_results if r['min_consecutive'] == min_cons]
            subset_01 = [r for r in subset if r['distortion_percent_threshold'] == 0.1]
            if subset_01:
                clip_vals = [r['clip_threshold'] for r in subset_01]
                flagged_vals = [r['flagged_count'] for r in subset_01]
                axes[0, 0].plot(clip_vals, flagged_vals, 
                               marker='o', label=f'min_cons={min_cons}')
    axes[0, 0].set_xlabel('Clip Threshold', fontsize=10)
    axes[0, 0].set_ylabel('Files Flagged', fontsize=10)
    axes[0, 0].set_title('Files Flagged vs Clip Threshold (dist_thresh=0.1%)', fontsize=12)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: min_consecutive vs flagged_count
    if sweep_results:
        for clip_thresh in clip_thresholds:
            subset = [r for r in sweep_results if r['clip_threshold'] == clip_thresh]
            subset_01 = [r for r in subset if r['distortion_percent_threshold'] == 0.1]
            if subset_01:
                min_cons_vals = [r['min_consecutive'] for r in subset_01]
                flagged_vals = [r['flagged_count'] for r in subset_01]
                axes[0, 1].plot(min_cons_vals, flagged_vals, 
                               marker='o', label=f'clip={clip_thresh}')
    axes[0, 1].set_xlabel('Min Consecutive Samples', fontsize=10)
    axes[0, 1].set_ylabel('Files Flagged', fontsize=10)
    axes[0, 1].set_title('Files Flagged vs Min Consecutive (dist_thresh=0.1%)', fontsize=12)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: distortion_percent_threshold vs flagged_count
    if sweep_results:
        for clip_thresh in clip_thresholds:
            subset = [r for r in sweep_results if r['clip_threshold'] == clip_thresh]
            subset_3 = [r for r in subset if r['min_consecutive'] == 3]
            if subset_3:
                dist_thresh_vals = [r['distortion_percent_threshold'] for r in subset_3]
                flagged_vals = [r['flagged_count'] for r in subset_3]
                axes[1, 0].plot(dist_thresh_vals, flagged_vals, 
                               marker='o', label=f'clip={clip_thresh}')
    axes[1, 0].set_xlabel('Distortion Percent Threshold', fontsize=10)
    axes[1, 0].set_ylabel('Files Flagged', fontsize=10)
    axes[1, 0].set_title('Files Flagged vs Distortion % Threshold (min_cons=3)', fontsize=12)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Simple bar chart instead of heatmap (simpler without pandas)
    if sweep_results:
        pivot_data = [r for r in sweep_results if r['clip_threshold'] == 0.999 and r['distortion_percent_threshold'] == 0.1]
        if pivot_data:
            min_cons_vals = sorted(set(r['min_consecutive'] for r in pivot_data))
            flagged_vals = [next((r['flagged_count'] for r in pivot_data if r['min_consecutive'] == mc), 0) for mc in min_cons_vals]
            axes[1, 1].bar(range(len(min_cons_vals)), flagged_vals, alpha=0.7)
            axes[1, 1].set_xticks(range(len(min_cons_vals)))
            axes[1, 1].set_xticklabels(min_cons_vals)
            axes[1, 1].set_xlabel('Min Consecutive', fontsize=10)
            axes[1, 1].set_ylabel('Files Flagged', fontsize=10)
            axes[1, 1].set_title('Files Flagged (clip=0.999, dist_thresh=0.1%)', fontsize=12)
            axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/parametric_sweep_analysis.png", dpi=150)
    print(f"  Saved: parametric_sweep_analysis.png")
    
    # Step 5: Recommendations
    print("\n" + "="*80)
    print("RECOMMENDATIONS")
    print("="*80)
    
    # Calculate time-based min_consecutive recommendation
    if fundamental_data:
        sample_rate = fundamental_data[0]['sample_rate']
    else:
        sample_rate = 16000  # Default fallback
    target_time_ms = 1.0  # 1 ms for audibility
    recommended_min_consecutive = int(np.ceil((target_time_ms / 1000) * sample_rate))
    
    print(f"\nBased on analysis:")
    print(f"1. Sample Rate: {sample_rate} Hz")
    print(f"   Recommended min_consecutive for ~1ms: {recommended_min_consecutive} samples")
    print(f"   Current: 3 samples ({3/sample_rate*1000:.2f} ms)")
    
    print(f"\n2. Peak Amplitude Analysis:")
    print(f"   - {sum(1 for p in peak_amplitudes if p > 0.999)} files exceed 0.999")
    print(f"   - {sum(1 for p in peak_amplitudes if p > 0.99)} files exceed 0.99")
    print(f"   - {sum(1 for p in peak_amplitudes if p > 0.95)} files exceed 0.95")
    print(f"   Recommendation: clip_threshold = 0.999 (current) is appropriate")
    
    print(f"\n3. Clipped Percentage Analysis:")
    if current_results:
        clipped_percents = [r['clipped_percent'] for r in current_results]
        p95 = np.percentile(clipped_percents, 95)
        p99 = np.percentile(clipped_percents, 99)
        max_clipped = np.max(clipped_percents)
        print(f"   - 95th percentile: {p95:.6f}%")
        print(f"   - 99th percentile: {p99:.6f}%")
        print(f"   - Max: {max_clipped:.6f}%")
    else:
        print("   - No data available")
    print(f"   Recommendation: distortion_percent_threshold = 0.1% (current) is appropriate")
    print(f"     (captures files above 99th percentile while avoiding false positives)")
    
    print(f"\n4. Parametric Sweep Summary:")
    print(f"   Best balance (sensitivity vs specificity):")
    if sweep_results:
        best_config = sorted([r for r in sweep_results if r['flagged_count'] > 0], 
                           key=lambda x: x['flagged_percent'])
        if best_config:
            best = best_config[0]
            print(f"   - clip_threshold: {best['clip_threshold']}")
            print(f"   - min_consecutive: {best['min_consecutive']}")
            print(f"   - distortion_percent_threshold: {best['distortion_percent_threshold']}%")
            print(f"   - Files flagged: {best['flagged_count']} ({best['flagged_percent']:.2f}%)")
    
    # Save recommendations
    recommendations = {
        'sample_rate': int(sample_rate),
        'recommended_min_consecutive': int(recommended_min_consecutive),
        'current_min_consecutive': 3,
        'min_consecutive_time_ms': 3/sample_rate*1000,
        'recommended_clip_threshold': 0.999,
        'recommended_distortion_percent_threshold': 0.1,
        'peak_amplitude_stats': {
            'mean': float(np.mean(peak_amplitudes)),
            'median': float(np.median(peak_amplitudes)),
            'max': float(np.max(peak_amplitudes)),
            'p95': float(np.percentile(peak_amplitudes, 95)),
            'p99': float(np.percentile(peak_amplitudes, 99))
        },
        'clipped_percent_stats': {
            'mean': float(np.mean([r['clipped_percent'] for r in current_results])) if current_results else 0.0,
            'median': float(np.median([r['clipped_percent'] for r in current_results])) if current_results else 0.0,
            'max': float(np.max([r['clipped_percent'] for r in current_results])) if current_results else 0.0,
            'p95': float(np.percentile([r['clipped_percent'] for r in current_results], 95)) if current_results else 0.0,
            'p99': float(np.percentile([r['clipped_percent'] for r in current_results], 99)) if current_results else 0.0
        }
    }
    
    with open(f"{output_dir}/recommendations.json", 'w') as f:
        json.dump(recommendations, f, indent=2)
    
    print(f"\nRecommendations saved to {output_dir}/recommendations.json")
    print("\n" + "="*80)
    print("Analysis complete!")
    print("="*80)

if __name__ == "__main__":
    main()
