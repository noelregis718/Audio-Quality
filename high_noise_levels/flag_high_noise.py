"""
High Noise Flagging Script
Author: Noel Regis
GitHub: @noelregis718
Email: noel.regis04@gmail.com
"""

import numpy as np
import csv
from pathlib import Path
from tqdm import tqdm

def load_snr_results(csv_path):
    """
    Load SNR results from CSV file.
    
    Args:
        csv_path: Path to SNR analysis results CSV
    
    Returns:
        dict: Dictionary mapping filename to SNR value
    """
    snr_map = {}
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = row['filename']
            snr_db = float(row['snr_db'])
            snr_map[filename] = snr_db
    return snr_map

def flag_high_noise(snr_value, threshold):
    """
    Flag audio file as high noise based on SNR threshold.
    
    Args:
        snr_value: SNR in dB
        threshold: Threshold in dB (files below this are flagged)
    
    Returns:
        tuple: (is_high_noise: bool, flag_message: str)
    """
    if snr_value < threshold:
        return True, "High noise detected"
    else:
        return False, "Acceptable noise level"

def batch_flag_noise(snr_results_csv, threshold=None, output_csv=None):
    """
    Batch process SNR results to flag high noise files.
    
    Args:
        snr_results_csv: Path to SNR analysis results CSV
        threshold: SNR threshold in dB (if None, uses suggested threshold from analysis)
        output_csv: Path to output CSV (if None, auto-generates)
    
    Returns:
        dict: Summary statistics
    """
    # Load SNR results
    print(f"Loading SNR results from {snr_results_csv}...")
    snr_map = load_snr_results(snr_results_csv)
    
    if not snr_map:
        print("Error: No SNR results found!")
        return None
    
    # Determine threshold
    if threshold is None:
        # Use stricter percentile-based threshold from fundamental analysis
        # 25th percentile = 24.12 dB (more strict, focuses on likely noisy files)
        # Alternative: mean - 1 std = 20.48 dB (more lenient)
        snr_values = list(snr_map.values())
        threshold = np.percentile(snr_values, 25)
        print(f"Using auto-calculated strict threshold: {threshold:.2f} dB (25th percentile)")
        print(f"  This focuses on files with moderate SNR that are likely noisy,")
        print(f"  while excluding very low SNR files that may just be quiet/silent.")
    else:
        print(f"Using provided threshold: {threshold:.2f} dB")
    
    # Process each file
    results = []
    high_noise_count = 0
    
    print(f"\nFlagging {len(snr_map)} files...")
    for filename, snr_db in tqdm(sorted(snr_map.items()), desc="Flagging noise"):
        is_high_noise, flag_message = flag_high_noise(snr_db, threshold)
        
        if is_high_noise:
            high_noise_count += 1
        
        results.append({
            'filename': filename,
            'snr_db': f"{snr_db:.2f}",
            'threshold_db': f"{threshold:.2f}",
            'is_high_noise': 'Yes' if is_high_noise else 'No',
            'flag_message': flag_message
        })
    
    # Generate output CSV path
    if output_csv is None:
        output_dir = Path(snr_results_csv).parent
        threshold_str = f"{threshold:.2f}".replace('.', '_')
        output_csv = output_dir / f'high_noise_flags_threshold_{threshold_str}.csv'
    
    # Save results
    output_path = Path(output_csv)
    fieldnames = ['filename', 'snr_db', 'threshold_db', 'is_high_noise', 'flag_message']
    
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    # Print summary
    print(f"\n{'='*80}")
    print("HIGH NOISE FLAGGING SUMMARY")
    print(f"{'='*80}")
    print(f"Total files processed: {len(results)}")
    print(f"Files flagged as high noise: {high_noise_count} ({high_noise_count/len(results)*100:.1f}%)")
    print(f"Files with acceptable noise: {len(results) - high_noise_count} ({(len(results) - high_noise_count)/len(results)*100:.1f}%)")
    print(f"Threshold used: {threshold:.2f} dB")
    print(f"\nResults saved to: {output_path}")
    print(f"{'='*80}\n")
    
    # List high noise files
    if high_noise_count > 0:
        print("Files flagged as HIGH NOISE:")
        print("-" * 80)
        for result in results:
            if result['is_high_noise'] == 'Yes':
                print(f"  {result['filename']}: SNR = {result['snr_db']} dB")
        print("-" * 80)
        print()
    
    return {
        'total_files': len(results),
        'high_noise_count': high_noise_count,
        'acceptable_count': len(results) - high_noise_count,
        'threshold': threshold,
        'output_path': str(output_path)
    }

def flag_single_file(snr_results_csv, filename, threshold=None):
    """
    Flag a single file for high noise.
    
    Args:
        snr_results_csv: Path to SNR analysis results CSV
        filename: Name of the file to check
        threshold: SNR threshold in dB (if None, uses suggested threshold)
    
    Returns:
        dict: Result for the file
    """
    snr_map = load_snr_results(snr_results_csv)
    
    if filename not in snr_map:
        print(f"Error: {filename} not found in SNR results!")
        return None
    
    if threshold is None:
        snr_values = list(snr_map.values())
        mean_snr = np.mean(snr_values)
        std_snr = np.std(snr_values)
        threshold = mean_snr - std_snr
    
    snr_db = snr_map[filename]
    is_high_noise, flag_message = flag_high_noise(snr_db, threshold)
    
    result = {
        'filename': filename,
        'snr_db': snr_db,
        'threshold_db': threshold,
        'is_high_noise': is_high_noise,
        'flag_message': flag_message
    }
    
    print(f"\n{'='*80}")
    print(f"File: {filename}")
    print(f"{'='*80}")
    print(f"SNR: {snr_db:.2f} dB")
    print(f"Threshold: {threshold:.2f} dB")
    print(f"Status: {flag_message}")
    print(f"{'='*80}\n")
    
    return result

def main():
    """Main function for command-line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Flag high noise audio files based on SNR analysis results'
    )
    parser.add_argument(
        '--snr-results',
        type=str,
        default='high_noise_levels/snr_analysis_results.csv',
        help='Path to SNR analysis results CSV'
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=None,
        help='SNR threshold in dB (default: auto-calculate from mean - 1 std)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output CSV path (default: auto-generate based on threshold)'
    )
    parser.add_argument(
        '--file',
        type=str,
        default=None,
        help='Check a single file instead of batch processing'
    )
    
    args = parser.parse_args()
    
    if args.file:
        # Single file mode
        flag_single_file(args.snr_results, args.file, args.threshold)
    else:
        # Batch mode
        batch_flag_noise(args.snr_results, args.threshold, args.output)

if __name__ == "__main__":
    main()
