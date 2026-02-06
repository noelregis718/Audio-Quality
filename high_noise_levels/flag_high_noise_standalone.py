"""
Standalone script to flag high noise files based on SNR analysis results.
Uses the results from fundamental_snr_analysis.py

Author: Noel Regis
GitHub: @noelregis718
Email: noel.regis04@gmail.com
"""
import csv
import numpy as np
from pathlib import Path

# Configuration
SNR_RESULTS_CSV = 'high_noise_levels/snr_analysis_results.csv'
OUTPUT_CSV = 'high_noise_levels/high_noise_flags.csv'

# Threshold options (from fundamental analysis)
# Conservative: mean - 1 std = 20.48 dB
# Percentile-based: 25th percentile = 24.12 dB (more strict - recommended)
USE_CONSERVATIVE_THRESHOLD = False  # Set to False to use percentile-based (stricter)

def load_snr_results(csv_path):
    """Load SNR results from CSV."""
    snr_map = {}
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = row['filename']
            snr_db = float(row['snr_db'])
            snr_map[filename] = snr_db
    return snr_map

def main():
    """Main function to flag high noise files."""
    print("="*80)
    print("HIGH NOISE FLAGGING")
    print("="*80)
    
    # Load SNR results
    print(f"\nLoading SNR results from {SNR_RESULTS_CSV}...")
    snr_map = load_snr_results(SNR_RESULTS_CSV)
    
    if not snr_map:
        print("Error: No SNR results found!")
        return
    
    print(f"Loaded SNR data for {len(snr_map)} files")
    
    # Calculate threshold
    snr_values = list(snr_map.values())
    mean_snr = np.mean(snr_values)
    std_snr = np.std(snr_values)
    median_snr = np.median(snr_values)
    q25_snr = np.percentile(snr_values, 25)
    
    if USE_CONSERVATIVE_THRESHOLD:
        threshold = mean_snr - std_snr
        threshold_type = "Conservative (mean - 1 std)"
    else:
        threshold = q25_snr
        threshold_type = "Percentile-based (25th percentile)"
    
    print(f"\nThreshold calculation:")
    print(f"  Mean SNR: {mean_snr:.2f} dB")
    print(f"  Std Dev: {std_snr:.2f} dB")
    print(f"  Median SNR: {median_snr:.2f} dB")
    print(f"  25th Percentile: {q25_snr:.2f} dB")
    print(f"\nUsing {threshold_type}")
    print(f"Threshold: {threshold:.2f} dB")
    
    # Flag files
    print(f"\nFlagging files...")
    results = []
    high_noise_files = []
    
    for filename, snr_db in sorted(snr_map.items()):
        is_high_noise = snr_db < threshold
        flag_message = "High noise detected" if is_high_noise else "Acceptable noise level"
        
        if is_high_noise:
            high_noise_files.append((filename, snr_db))
        
        results.append({
            'filename': filename,
            'snr_db': f"{snr_db:.2f}",
            'threshold_db': f"{threshold:.2f}",
            'is_high_noise': 'Yes' if is_high_noise else 'No',
            'flag_message': flag_message
        })
    
    # Save results
    output_path = Path(OUTPUT_CSV)
    fieldnames = ['filename', 'snr_db', 'threshold_db', 'is_high_noise', 'flag_message']
    
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    # Print summary
    print(f"\n{'='*80}")
    print("FLAGGING SUMMARY")
    print(f"{'='*80}")
    print(f"Total files processed: {len(results)}")
    print(f"Files flagged as high noise: {len(high_noise_files)} ({len(high_noise_files)/len(results)*100:.1f}%)")
    print(f"Files with acceptable noise: {len(results) - len(high_noise_files)} ({(len(results) - len(high_noise_files))/len(results)*100:.1f}%)")
    print(f"Threshold used: {threshold:.2f} dB ({threshold_type})")
    print(f"\nResults saved to: {output_path}")
    print(f"{'='*80}")
    
    # List high noise files
    if high_noise_files:
        print(f"\n{'='*80}")
        print("FILES FLAGGED AS HIGH NOISE:")
        print(f"{'='*80}")
        for filename, snr_db in sorted(high_noise_files, key=lambda x: x[1]):  # Sort by SNR
            print(f"  {filename}: SNR = {snr_db:.2f} dB")
        print(f"{'='*80}")
    
    print("\nFlagging complete!")

if __name__ == "__main__":
    main()
