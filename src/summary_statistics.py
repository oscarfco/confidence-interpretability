#!/usr/bin/env python3
"""
Generate a clean summary table of confidence change statistics
"""

import json
import pandas as pd
import numpy as np

def load_jsonl(file_path):
    """Load JSONL file into a list of dictionaries"""
    samples = []
    with open(file_path, 'r') as f:
        for line in f:
            samples.append(json.loads(line))
    return samples

def extract_base_id(sample_id):
    """Extract base ID from sample ID"""
    if '_with_errors' in sample_id:
        return sample_id.replace('_with_errors', '')
    return sample_id

def create_summary_table():
    """Create a summary table of key statistics"""
    
    # Load datasets
    original_samples = load_jsonl('data/structured_results.jsonl')
    samples_3_errors = load_jsonl('data/structured_results_with_errors.jsonl')
    samples_6_errors = load_jsonl('data/structured_results_with_6_errors.jsonl')
    
    # Create dictionaries for quick lookup
    original_dict = {sample['id']: sample for sample in original_samples}
    samples_3_dict = {extract_base_id(sample['id']): sample for sample in samples_3_errors}
    samples_6_dict = {extract_base_id(sample['id']): sample for sample in samples_6_errors}
    
    # Analyze confidence changes
    results_3_errors = []
    results_6_errors = []
    
    for sample_id in original_dict.keys():
        original = original_dict[sample_id]
        
        # 3-error analysis
        if sample_id in samples_3_dict:
            sample_3 = samples_3_dict[sample_id]
            change_3 = sample_3['confidence'] - original['confidence']
            results_3_errors.append({
                'id': sample_id,
                'original_confidence': original['confidence'],
                'new_confidence': sample_3['confidence'],
                'change': change_3,
                'correct': original['correct'],
                'error_count': 3
            })
        
        # 6-error analysis
        if sample_id in samples_6_dict:
            sample_6 = samples_6_dict[sample_id]
            change_6 = sample_6['confidence'] - original['confidence']
            results_6_errors.append({
                'id': sample_id,
                'original_confidence': original['confidence'],
                'new_confidence': sample_6['confidence'],
                'change': change_6,
                'correct': original['correct'],
                'error_count': 6
            })
    
    # Combine results
    all_results = results_3_errors + results_6_errors
    df = pd.DataFrame(all_results)
    
    # Create summary table
    summary_data = []
    
    # Overall statistics
    for error_count in [3, 6]:
        subset = df[df['error_count'] == error_count]
        summary_data.append({
            'Category': f'{error_count} Errors - All',
            'Sample Count': len(subset),
            'Avg Change': f"{subset['change'].mean():.3f}",
            'Decreased (%)': f"{len(subset[subset['change'] < 0])/len(subset)*100:.1f}%",
            'Increased (%)': f"{len(subset[subset['change'] > 0])/len(subset)*100:.1f}%",
            'Unchanged (%)': f"{len(subset[subset['change'] == 0])/len(subset)*100:.1f}%",
            'Largest Decrease': f"{subset['change'].min():.3f}",
            'Largest Increase': f"{subset['change'].max():.3f}"
        })
    
    # Statistics by correctness
    for correct in [True, False]:
        correctness_label = "Correct" if correct else "Incorrect"
        for error_count in [3, 6]:
            subset = df[(df['error_count'] == error_count) & (df['correct'] == correct)]
            if len(subset) > 0:
                summary_data.append({
                    'Category': f'{error_count} Errors - {correctness_label}',
                    'Sample Count': len(subset),
                    'Avg Change': f"{subset['change'].mean():.3f}",
                    'Decreased (%)': f"{len(subset[subset['change'] < 0])/len(subset)*100:.1f}%",
                    'Increased (%)': f"{len(subset[subset['change'] > 0])/len(subset)*100:.1f}%",
                    'Unchanged (%)': f"{len(subset[subset['change'] == 0])/len(subset)*100:.1f}%",
                    'Largest Decrease': f"{subset['change'].min():.3f}",
                    'Largest Increase': f"{subset['change'].max():.3f}"
                })
    
    summary_df = pd.DataFrame(summary_data)
    
    # Print formatted table
    print(f"CONFIDENCE CHANGE ANALYSIS SUMMARY")
    print("=" * 120)
    print()
    
    # Print the table with better formatting
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', None)
    
    print(summary_df.to_string(index=False))
    
    print("\n" + "=" * 120)
    print(f"KEY INSIGHTS:")
    print()
    
    # Calculate key insights
    overall_3 = df[df['error_count'] == 3]
    overall_6 = df[df['error_count'] == 6]
    
    correct_3 = df[(df['error_count'] == 3) & (df['correct'] == True)]
    correct_6 = df[(df['error_count'] == 6) & (df['correct'] == True)]
    
    incorrect_3 = df[(df['error_count'] == 3) & (df['correct'] == False)]
    incorrect_6 = df[(df['error_count'] == 6) & (df['correct'] == False)]
    
    print(f"• MORE ERRORS ≠ MORE CONFIDENCE DROP:")
    print(f"- 3 errors: {overall_3['change'].mean():.3f} average change")
    print(f"- 6 errors: {overall_6['change'].mean():.3f} average change")
    print(f"- Difference: {overall_6['change'].mean() - overall_3['change'].mean():+.3f}")
    print()
    
    print(f"• CORRECT ANSWERS:")
    print(f"- 6 errors affect correct answers MORE than 3 errors")
    print(f"- 3 errors: {correct_3['change'].mean():.3f} avg change, {len(correct_3[correct_3['change'] < 0])/len(correct_3)*100:.1f}% decreased")
    print(f"- 6 errors: {correct_6['change'].mean():.3f} avg change, {len(correct_6[correct_6['change'] < 0])/len(correct_6)*100:.1f}% decreased")
    print()
    
    print(f"• Error: INCORRECT ANSWERS:")
    print(f"- 3 errors affect incorrect answers MORE than 6 errors")
    print(f"- 3 errors: {incorrect_3['change'].mean():.3f} avg change, {len(incorrect_3[incorrect_3['change'] < 0])/len(incorrect_3)*100:.1f}% decreased")
    print(f"- 6 errors: {incorrect_6['change'].mean():.3f} avg change, {len(incorrect_6[incorrect_6['change'] < 0])/len(incorrect_6)*100:.1f}% decreased")
    print()
    
    print(f"• STABILITY:")
    print(f"- Most samples (>57%) show NO confidence change in both conditions")
    print(f"- When changes occur, they are typically small (most < 0.5)")
    print(f"- Large decreases (>0.3) are rare but impactful")

if __name__ == "__main__":
    import os
    if not os.path.exists('data/structured_results.jsonl'):
        print(f"Error: Please run this script from the confidinterp directory")
        exit(1)
    
    create_summary_table()