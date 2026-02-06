"""
Fundamental SNR Analysis Script
Author: Noel Regis
GitHub: @noelregis718
Email: noel.regis04@gmail.com
"""

import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
import os
from pathlib import Path
from tqdm import tqdm

def estimate_snr(file_path, frame_duration=0.02, energy_percentile=5, min_frames_for_noise=5):
    """
    Estimate SNR (Signal-to-Noise Ratio) for an audio file.
    
    Method: 
    - Divide audio into frames
    - Compute energy (RMS) for each frame
    - Use low percentile (e.g., 5th) to estimate noise floor
    - Use high percentile or max to estimate signal level
    - SNR = 10 * log10(signal_power / noise_power)
    
    Args:
        file_path: Path to audio file
        frame_duration: Duration of each frame in seconds (default 0.02 = 20ms)
        energy_percentile: Percentile to use for noise floor estimation (default 5)
        min_frames_for_noise: Minimum frames needed for reliable noise estimation (default 5)
    
    Returns:
        tuple: (SNR in dB, signal_level) or (None, None) if estimation fails
    """
    try:
        # Load audio
        audio, sample_rate = sf.read(str(file_path))
        
        # Convert stereo to mono if needed
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        
        # Normalize to float
        audio = audio.astype(float)
        
        # Calculate frame size in samples
        frame_size = int(frame_duration * sample_rate)
        
        if frame_size < 1:
            return None, None
        
        # Divide into frames (non-overlapping)
        num_frames = len(audio) // frame_size
        
        if num_frames < min_frames_for_noise:
            return None, None
        
        # Compute RMS energy for each frame
        frame_energies = []
        for i in range(num_frames):
            frame = audio[i * frame_size:(i + 1) * frame_size]
            rms = np.sqrt(np.mean(frame ** 2))
            frame_energies.append(rms)
        
        frame_energies = np.array(frame_energies)
        
        # Remove zeros to avoid log issues
        frame_energies = frame_energies[frame_energies > 0]
        
        if len(frame_energies) < min_frames_for_noise:
            return None, None
        
        # Estimate noise floor using low percentile
        noise_floor = np.percentile(frame_energies, energy_percentile)
        
        # Estimate signal level using high percentile (e.g., 95th) or max
        # Using 95th percentile is more robust than max (less sensitive to outliers)
        signal_level = np.percentile(frame_energies, 95)
        
        # Avoid division by zero or negative values
        if noise_floor <= 0 or signal_level <= 0:
            return None, None
        
        # Calculate SNR in dB
        # SNR = 10 * log10(signal_power / noise_power)
        # Since we're using RMS (which is sqrt of power), we square them
        snr_db = 10 * np.log10((signal_level ** 2) / (noise_floor ** 2))
        
        # Also return signal level for context (to distinguish quiet vs noisy)
        return snr_db, signal_level
        
    except Exception as e:
        print(f"Error estimating SNR for {file_path}: {e}")
        return None, None

def analyze_dataset(directory):
    """
    Analyze SNR distribution across a dataset of audio files.
    
    Args:
        directory: Directory containing WAV files
    
    Returns:
        dict: Statistics and SNR values, or None if analysis fails
    """
    directory = Path(directory)
    snrs = []
    file_snr_map = {}
    
    # Get all WAV files
    wav_files = sorted(list(directory.glob("*.wav")))
    
    if len(wav_files) == 0:
        print(f"Error: No WAV files found in {directory}")
        return None
    
    print(f"Processing {len(wav_files)} audio files...\n")
    
    # Process each file
    file_signal_level_map = {}
    for wav_file in tqdm(wav_files, desc="Computing SNR"):
        snr, signal_level = estimate_snr(wav_file)
        if snr is not None:
            snrs.append(snr)
            file_snr_map[wav_file.name] = snr
            file_signal_level_map[wav_file.name] = signal_level
        else:
            print(f"Warning: Could not estimate SNR for {wav_file.name}")
    
    if not snrs:
        print("Error: No valid SNRs computed")
        return None
    
    # Statistics
    snrs_array = np.array(snrs)
    mean_snr = np.mean(snrs_array)
    median_snr = np.median(snrs_array)
    std_snr = np.std(snrs_array)
    min_snr = np.min(snrs_array)
    max_snr = np.max(snrs_array)
    q25_snr = np.percentile(snrs_array, 25)
    q75_snr = np.percentile(snrs_array, 75)
    
    print(f"\n{'='*80}")
    print("DATASET SNR STATISTICS")
    print(f"{'='*80}")
    print(f"Number of files analyzed: {len(snrs)}")
    print(f"Mean SNR: {mean_snr:.2f} dB")
    print(f"Median SNR: {median_snr:.2f} dB")
    print(f"Std Dev: {std_snr:.2f} dB")
    print(f"Min SNR: {min_snr:.2f} dB")
    print(f"Max SNR: {max_snr:.2f} dB")
    print(f"25th Percentile: {q25_snr:.2f} dB")
    print(f"75th Percentile: {q75_snr:.2f} dB")
    
    # Suggested threshold: mean - 1 std for conservative flagging
    suggested_threshold_conservative = mean_snr - std_snr
    # Alternative: use 25th percentile (flags bottom 25%)
    suggested_threshold_percentile = q25_snr
    
    print(f"\n{'='*80}")
    print("SUGGESTED THRESHOLDS")
    print(f"{'='*80}")
    print(f"Conservative (mean - 1 std): {suggested_threshold_conservative:.2f} dB")
    print(f"Percentile-based (25th percentile): {suggested_threshold_percentile:.2f} dB")
    print(f"\nInterpretation:")
    print(f"  - Files with SNR < {suggested_threshold_conservative:.2f} dB are likely noisy")
    print(f"  - Files with SNR < {suggested_threshold_percentile:.2f} dB are in bottom 25%")
    print(f"{'='*80}\n")
    
    return {
        'snrs': snrs,
        'file_snr_map': file_snr_map,
        'file_signal_level_map': file_signal_level_map,
        'mean_snr': mean_snr,
        'median_snr': median_snr,
        'std_snr': std_snr,
        'min_snr': min_snr,
        'max_snr': max_snr,
        'q25_snr': q25_snr,
        'q75_snr': q75_snr,
        'suggested_threshold_conservative': suggested_threshold_conservative,
        'suggested_threshold_percentile': suggested_threshold_percentile,
        'num_files': len(snrs)
    }

def plot_snr_distribution(results, output_dir="."):
    """
    Create histogram of SNR distribution.
    
    Args:
        results: Dictionary from analyze_dataset()
        output_dir: Directory to save plot
    """
    if results is None:
        return
    
    output_dir = Path(output_dir)
    snrs = results['snrs']
    
    # Create histogram
    plt.figure(figsize=(10, 6))
    plt.hist(snrs, bins=20, edgecolor='black', alpha=0.7)
    plt.xlabel('SNR (dB)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('SNR Distribution in Test Dataset', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    # Add vertical lines for statistics
    plt.axvline(results['mean_snr'], color='red', linestyle='--', linewidth=2, 
                label=f'Mean: {results["mean_snr"]:.2f} dB')
    plt.axvline(results['median_snr'], color='blue', linestyle='--', linewidth=2, 
                label=f'Median: {results["median_snr"]:.2f} dB')
    plt.axvline(results['suggested_threshold_conservative'], color='orange', 
                linestyle=':', linewidth=2, 
                label=f'Suggested Threshold: {results["suggested_threshold_conservative"]:.2f} dB')
    
    plt.legend()
    plt.tight_layout()
    
    output_path = output_dir / 'snr_distribution_histogram.png'
    plt.savefig(output_path, dpi=150)
    print(f"Saved: {output_path}")
    plt.close()

def save_results_csv(results, output_dir="."):
    """
    Save SNR results to CSV file.
    
    Args:
        results: Dictionary from analyze_dataset()
        output_dir: Directory to save CSV
    """
    if results is None:
        return
    
    import csv
    
    output_dir = Path(output_dir)
    output_path = output_dir / 'snr_analysis_results.csv'
    
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'snr_db', 'signal_level'])
        
        for filename, snr in sorted(results['file_snr_map'].items()):
            signal_level = results['file_signal_level_map'].get(filename, 0.0)
            writer.writerow([filename, f"{snr:.2f}", f"{signal_level:.6f}"])
    
    print(f"Saved: {output_path}")

def main():
    """Main function to run the fundamental SNR analysis."""
    dataset_dir = Path("./Test_Dataset")
    output_dir = Path("./high_noise_levels")
    
    # Create output directory if it doesn't exist
    output_dir.mkdir(exist_ok=True)
    
    if not dataset_dir.exists():
        print(f"Error: {dataset_dir} directory not found!")
        return
    
    # Run analysis
    results = analyze_dataset(dataset_dir)
    
    if results is None:
        return
    
    # Create visualization
    print("\nGenerating visualization...")
    plot_snr_distribution(results, output_dir=output_dir)
    
    # Save results to CSV
    print("\nSaving results to CSV...")
    save_results_csv(results, output_dir=output_dir)
    
    print("\nAnalysis complete!")

if __name__ == "__main__":
    main()
