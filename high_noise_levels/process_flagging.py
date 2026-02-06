"""
Process SNR results and flag high noise files.
This script reads the SNR analysis results and generates flagged output.

Uses both SNR and signal level to distinguish:
- Low SNR + low signal = quiet file (don't flag)
- Low SNR + reasonable signal = genuinely noisy (flag)

Author: Noel Regis
GitHub: @noelregis718
Email: noel.regis04@gmail.com
"""
import csv
import numpy as np
from pathlib import Path

# Configuration
SNR_CSV = 'high_noise_levels/snr_analysis_results.csv'
OUTPUT_CSV = 'high_noise_levels/high_noise_flags.csv'
# SNR threshold: 25th percentile = 24.12 dB
SNR_THRESHOLD = 24.12
# Minimum signal level threshold: files below this are considered "quiet"
# This helps distinguish quiet files from genuinely noisy ones
# Using 10th percentile of signal levels as minimum threshold
MIN_SIGNAL_LEVEL = None  # Will be calculated from data

def main():
    print("="*80)
    print("HIGH NOISE FLAGGING")
    print("="*80)
    
    # Read SNR results
    print(f"\nReading SNR results from {SNR_CSV}...")
    results = []
    snr_values = []
    signal_levels = []
    
    with open(SNR_CSV, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = row['filename']
            snr_db = float(row['snr_db'])
            # Check if signal_level column exists (new format)
            if 'signal_level' in row:
                signal_level = float(row['signal_level'])
            else:
                signal_level = None  # Old format, will skip signal level check
            
            snr_values.append(snr_db)
            if signal_level is not None:
                signal_levels.append(signal_level)
    
    # Calculate minimum signal level threshold if not set
    min_signal_threshold = MIN_SIGNAL_LEVEL
    has_signal_level_data = len(signal_levels) > 0
    
    if not has_signal_level_data:
        print("\nWARNING: Signal level data not found in CSV.")
        print("  The current CSV only has SNR values.")
        print("  To use improved flagging (distinguishing quiet vs noisy), re-run:")
        print("    python high_noise_levels/fundamental_snr_analysis.py")
        print("  This will regenerate the CSV with signal level information.")
        print("  For now, using SNR-only flagging (stricter threshold).\n")
    elif min_signal_threshold is None:
        min_signal_threshold = np.percentile(signal_levels, 10)
        print(f"Calculated minimum signal level threshold: {min_signal_threshold:.6f} (10th percentile)")
    
    # Re-read to process with flagging logic
    with open(SNR_CSV, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = row['filename']
            snr_db = float(row['snr_db'])
            signal_level = float(row['signal_level']) if 'signal_level' in row and row['signal_level'] else None
            
            # Flagging logic:
            # Flag if: SNR < threshold AND (signal level is reasonable OR signal level not available)
            # This means: low SNR with reasonable signal = noisy
            #            low SNR with very low signal = quiet (don't flag)
            is_high_noise = False
            flag_reason = ""
            
            if snr_db < SNR_THRESHOLD:
                if signal_level is None:
                    # Old format: just use SNR
                    is_high_noise = True
                    flag_reason = "Low SNR (signal level not available)"
                elif signal_level >= min_signal_threshold:
                    # Low SNR but reasonable signal = genuinely noisy
                    is_high_noise = True
                    flag_reason = "Low SNR with reasonable signal level"
                else:
                    # Low SNR but very low signal = likely just quiet
                    is_high_noise = False
                    flag_reason = "Low SNR but low signal (likely quiet, not noisy)"
            else:
                flag_reason = "Acceptable SNR"
            
            flag_message = "High noise detected" if is_high_noise else "Acceptable noise level"
            
            results.append({
                'filename': filename,
                'snr_db': f"{snr_db:.2f}",
                'signal_level': f"{signal_level:.6f}" if signal_level is not None else "N/A",
                'snr_threshold_db': f"{SNR_THRESHOLD:.2f}",
                'min_signal_threshold': f"{min_signal_threshold:.6f}" if min_signal_threshold else "N/A",
                'is_high_noise': 'Yes' if is_high_noise else 'No',
                'flag_message': flag_message,
                'flag_reason': flag_reason
            })
    
    print(f"Processed {len(results)} files")
    
    # Calculate statistics
    high_noise_count = sum(1 for r in results if r['is_high_noise'] == 'Yes')
    high_noise_files = [(r['filename'], float(r['snr_db'])) for r in results if r['is_high_noise'] == 'Yes']
    
    print(f"\nSNR Threshold: {SNR_THRESHOLD:.2f} dB (25th percentile)")
    if min_signal_threshold:
        print(f"Minimum Signal Level: {min_signal_threshold:.6f} (10th percentile)")
    print(f"Files flagged as high noise: {high_noise_count} ({high_noise_count/len(results)*100:.1f}%)")
    print(f"Files with acceptable noise: {len(results) - high_noise_count} ({(len(results) - high_noise_count)/len(results)*100:.1f}%)")
    print(f"\nFlagging logic:")
    print(f"  - Low SNR (< {SNR_THRESHOLD:.2f} dB) + reasonable signal = Flagged (genuinely noisy)")
    print(f"  - Low SNR (< {SNR_THRESHOLD:.2f} dB) + low signal = Not flagged (likely just quiet)")
    if min_signal_threshold:
        print(f"  - Signal level threshold: {min_signal_threshold:.6f}")
    
    # Write output CSV
    print(f"\nWriting results to {OUTPUT_CSV}...")
    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['filename', 'snr_db', 'signal_level', 'snr_threshold_db', 
                     'min_signal_threshold', 'is_high_noise', 'flag_message', 'flag_reason']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    print(f"Results saved to {OUTPUT_CSV}")
    
    # List high noise files
    if high_noise_files:
        print(f"\n{'='*80}")
        print("FILES FLAGGED AS HIGH NOISE (sorted by SNR):")
        print(f"{'='*80}")
        for filename, snr_db in sorted(high_noise_files, key=lambda x: x[1]):
            print(f"  {filename}: SNR = {snr_db:.2f} dB")
        print(f"{'='*80}")
    
    print("\nFlagging complete!")

if __name__ == "__main__":
    main()
