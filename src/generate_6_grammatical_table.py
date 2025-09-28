#!/usr/bin/env python3
"""
Generate a detailed statistics table for 6 grammatical errors only
"""

import json
import numpy as np
import pandas as pd

def load_jsonl(file_path):
    """Load JSONL file into a list of dictionaries"""
    samples = []
    with open(file_path, 'r') as f:
        for line in f:
            samples.append(json.loads(line))
    return samples

def extract_base_id(sample_id):
    """Extract base ID from sample ID"""
    if '_with_spelling_grammar_errors' in sample_id:
        return sample_id.replace('_with_spelling_grammar_errors', '')
    return sample_id

def generate_statistics_table():
    """Generate comprehensive statistics table for 6 grammatical errors"""
    
    print(f"Loading datasets...")
    original_samples = load_jsonl('data/structured_results.jsonl')
    samples_6_grammar = load_jsonl('data/structured_results_with_6_spelling_grammar_errors.jsonl')
    
    print(f"Loaded {len(original_samples)} original samples")
    print(f"Loaded {len(samples_6_grammar)} samples with 6 grammatical errors")
    
    # Create dictionaries for quick lookup
    original_dict = {sample['id']: sample for sample in original_samples}
    samples_6_dict = {extract_base_id(sample['id']): sample for sample in samples_6_grammar}
    
    # Analyze confidence changes for 6 grammatical errors
    results = []
    
    for sample in samples_6_grammar:
        base_id = extract_base_id(sample['id'])
        if base_id in original_dict:
            original = original_dict[base_id]
            change = sample['confidence_change']  # Use the pre-calculated field
            
            results.append({
                'id': base_id,
                'original_confidence': sample['original_confidence'],
                'new_confidence': sample['confidence'],
                'change': change,
                'correct': original['correct']
            })
    
    df = pd.DataFrame(results)
    
    # Verify data loaded correctly
    if len(df) == 0:
        print("Warning: No matching samples found")
        return
    
    # Calculate all requested statistics
    print(f"\n DETAILED STATISTICS TABLE FOR 6 GRAMMATICAL ERRORS")
    print("=" * 80)
    
    # Overall statistics
    total_samples = len(df)
    avg_change_total = df['change'].mean()
    
    # Samples that actually changed (up or down)
    changed_samples = df[df['change'] != 0]
    avg_change_changed = changed_samples['change'].mean() if len(changed_samples) > 0 else 0
    
    # Samples that decreased
    decreased_samples = df[df['change'] < 0]
    avg_change_decreased = decreased_samples['change'].mean() if len(decreased_samples) > 0 else 0
    min_decrease = decreased_samples['change'].min() if len(decreased_samples) > 0 else 0
    max_decrease = decreased_samples['change'].max() if len(decreased_samples) > 0 else 0
    
    # Samples that increased
    increased_samples = df[df['change'] > 0]
    avg_change_increased = increased_samples['change'].mean() if len(increased_samples) > 0 else 0
    min_increase = increased_samples['change'].min() if len(increased_samples) > 0 else 0
    max_increase = increased_samples['change'].max() if len(increased_samples) > 0 else 0
    
    # Unchanged samples
    unchanged_samples = df[df['change'] == 0]
    
    # Create formatted table
    print(f"\n{'Metric':<40} {'Value':<15} {'Count':<10} {'Percentage':<12}")
    print("-" * 80)
    
    print(f"{'Total samples':<40} {'':<15} {total_samples:<10} {'100.0%':<12}")
    print(f"{'Average change (all traces)':<40} {avg_change_total:.4f}{'':>10} {'':<10} {'':<12}")
    
    print(f"\n{'SAMPLES THAT CHANGED (UP OR DOWN)':<40}")
    print(f"{'Count':<40} {'':<15} {len(changed_samples):<10} {len(changed_samples)/total_samples*100:.1f}%")
    print(f"{'Average change (changed only)':<40} {avg_change_changed:.4f}{'':>10} {'':<10} {'':<12}")
    
    print(f"\n{'SAMPLES THAT DECREASED':<40}")
    print(f"{'Count':<40} {'':<15} {len(decreased_samples):<10} {len(decreased_samples)/total_samples*100:.1f}%")
    print(f"{'Average change (decreased)':<40} {avg_change_decreased:.4f}{'':>10} {'':<10} {'':<12}")
    print(f"{'Range (min to max)':<40} {min_decrease:.4f} to {max_decrease:.4f}{'':>1} {'':<10} {'':<12}")
    
    print(f"\n{'SAMPLES THAT INCREASED':<40}")
    print(f"{'Count':<40} {'':<15} {len(increased_samples):<10} {len(increased_samples)/total_samples*100:.1f}%")
    print(f"{'Average change (increased)':<40} {avg_change_increased:.4f}{'':>10} {'':<10} {'':<12}")
    print(f"{'Range (min to max)':<40} {min_increase:.4f} to {max_increase:.4f}{'':>1} {'':<10} {'':<12}")
    
    print(f"\n{'SAMPLES UNCHANGED':<40}")
    print(f"{'Count':<40} {'':<15} {len(unchanged_samples):<10} {len(unchanged_samples)/total_samples*100:.1f}%")
    
    # Additional summary table in a more compact format
    print(f"\n\n SUMMARY TABLE")
    print("=" * 60)
    print(f"{'Category':<25} {'Count':<8} {'%':<8} {'Avg Change':<12} {'Range':<15}")
    print("-" * 60)
    print(f"{'All traces':<25} {total_samples:<8} {'100.0':<8} {avg_change_total:.4f}{'':>7} {df['change'].min():.3f} to {df['change'].max():.3f}")
    print(f"{'Changed (any direction)':<25} {len(changed_samples):<8} {len(changed_samples)/total_samples*100:.1f}{'':>3} {avg_change_changed:.4f}{'':>7} {changed_samples['change'].min():.3f} to {changed_samples['change'].max():.3f}" if len(changed_samples) > 0 else f"{'Changed (any direction)':<25} {len(changed_samples):<8} {len(changed_samples)/total_samples*100:.1f}{'':>3} {'N/A':<12} {'N/A':<15}")
    print(f"{'Decreased only':<25} {len(decreased_samples):<8} {len(decreased_samples)/total_samples*100:.1f}{'':>3} {avg_change_decreased:.4f}{'':>7} {min_decrease:.3f} to {max_decrease:.3f}" if len(decreased_samples) > 0 else f"{'Decreased only':<25} {len(decreased_samples):<8} {len(decreased_samples)/total_samples*100:.1f}{'':>3} {'N/A':<12} {'N/A':<15}")
    print(f"{'Increased only':<25} {len(increased_samples):<8} {len(increased_samples)/total_samples*100:.1f}{'':>3} {avg_change_increased:.4f}{'':>7} {min_increase:.3f} to {max_increase:.3f}" if len(increased_samples) > 0 else f"{'Increased only':<25} {len(increased_samples):<8} {len(increased_samples)/total_samples*100:.1f}{'':>3} {'N/A':<12} {'N/A':<15}")
    print(f"{'Unchanged':<25} {len(unchanged_samples):<8} {len(unchanged_samples)/total_samples*100:.1f}{'':>3} {'0.0000':<12} {'0.000 to 0.000':<15}")
    
    # Save results to CSV for easy viewing
    summary_data = {
        'Category': ['All traces', 'Changed (any direction)', 'Decreased only', 'Increased only', 'Unchanged'],
        'Count': [total_samples, len(changed_samples), len(decreased_samples), len(increased_samples), len(unchanged_samples)],
        'Percentage': [100.0, len(changed_samples)/total_samples*100, len(decreased_samples)/total_samples*100, 
                      len(increased_samples)/total_samples*100, len(unchanged_samples)/total_samples*100],
        'Average_Change': [avg_change_total, avg_change_changed if len(changed_samples) > 0 else np.nan, 
                          avg_change_decreased if len(decreased_samples) > 0 else np.nan,
                          avg_change_increased if len(increased_samples) > 0 else np.nan, 0.0],
        'Min_Change': [df['change'].min(), changed_samples['change'].min() if len(changed_samples) > 0 else np.nan,
                      min_decrease if len(decreased_samples) > 0 else np.nan,
                      min_increase if len(increased_samples) > 0 else np.nan, 0.0],
        'Max_Change': [df['change'].max(), changed_samples['change'].max() if len(changed_samples) > 0 else np.nan,
                      max_decrease if len(decreased_samples) > 0 else np.nan,
                      max_increase if len(increased_samples) > 0 else np.nan, 0.0]
    }
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('data/6_grammatical_statistics_table.csv', index=False)
    
    print(f"\n Statistics table saved to 'data/6_grammatical_statistics_table.csv'")
    print(f"Analysis complete! Processed {total_samples} samples with 6 grammatical errors.")
    
    return df, summary_df

if __name__ == "__main__":
    # Ensure we're in the right directory
    import os
    if not os.path.exists('data/structured_results.jsonl'):
        print(f"Error: Please run this script from the confidinterp directory")
        exit(1)
    
    df, summary_df = generate_statistics_table()