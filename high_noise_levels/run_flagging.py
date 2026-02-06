"""
Simple script to run high noise flagging using the SNR analysis results.

Author: Noel Regis
GitHub: @noelregis718
Email: noel.regis04@gmail.com
"""
from flag_high_noise import batch_flag_noise

if __name__ == "__main__":
    # Run batch flagging with auto-calculated threshold
    results = batch_flag_noise(
        snr_results_csv='high_noise_levels/snr_analysis_results.csv',
        threshold=None,  # Auto-calculate from mean - 1 std
        output_csv='high_noise_levels/high_noise_flags.csv'
    )
    
    if results:
        print("\nFlagging complete!")
