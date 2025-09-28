#!/usr/bin/env python3
"""
Create a focused visualization highlighting the key insights from the confidence analysis
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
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
    if '_with_errors' in sample_id:
        return sample_id.replace('_with_errors', '')
    return sample_id

def create_key_insights_visualization():
    """Create a focused visualization of key insights"""
    
    # Load and process data
    original_samples = load_jsonl('data/structured_results.jsonl')
    samples_3_errors = load_jsonl('data/structured_results_with_errors.jsonl')
    samples_6_errors = load_jsonl('data/structured_results_with_6_errors.jsonl')
    
    # Create dictionaries for quick lookup
    original_dict = {sample['id']: sample for sample in original_samples}
    samples_3_dict = {extract_base_id(sample['id']): sample for sample in samples_3_errors}
    samples_6_dict = {extract_base_id(sample['id']): sample for sample in samples_6_errors}
    
    # Process results
    results = []
    for sample_id in original_dict.keys():
        original = original_dict[sample_id]
        
        if sample_id in samples_3_dict and sample_id in samples_6_dict:
            sample_3 = samples_3_dict[sample_id]
            sample_6 = samples_6_dict[sample_id]
            
            results.append({
                'id': sample_id,
                'original_confidence': original['confidence'],
                'confidence_3_errors': sample_3['confidence'],
                'confidence_6_errors': sample_6['confidence'],
                'change_3_errors': sample_3['confidence'] - original['confidence'],
                'change_6_errors': sample_6['confidence'] - original['confidence'],
                'correct': original['correct']
            })
    
    df = pd.DataFrame(results)
    
    # Create focused visualization
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Average confidence change by correctness
    categories = ['Correct Answers', 'Incorrect Answers']
    
    correct_3 = df[df['correct'] == True]['change_3_errors'].mean()
    correct_6 = df[df['correct'] == True]['change_6_errors'].mean()
    incorrect_3 = df[df['correct'] == False]['change_3_errors'].mean()
    incorrect_6 = df[df['correct'] == False]['change_6_errors'].mean()
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, [correct_3, incorrect_3], width, label='3 Errors', alpha=0.8, color='skyblue')
    bars2 = ax1.bar(x + width/2, [correct_6, incorrect_6], width, label='6 Errors', alpha=0.8, color='lightcoral')
    
    ax1.axhline(y=0, color='black', linestyle='-', alpha=0.7)
    ax1.set_xlabel('Answer Type')
    ax1.set_ylabel('Average Confidence Change')
    ax1.set_title('Key Finding: Different Error Impact by Answer Correctness')
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.annotate(f'{height:.3f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3 if height > 0 else -15),
                        textcoords="offset points",
                        ha='center', va='bottom' if height > 0 else 'top',
                        fontsize=10, fontweight='bold')
    
    # 2. Percentage with decreased confidence
    correct_pct_3 = len(df[(df['correct'] == True) & (df['change_3_errors'] < 0)]) / len(df[df['correct'] == True]) * 100
    correct_pct_6 = len(df[(df['correct'] == True) & (df['change_6_errors'] < 0)]) / len(df[df['correct'] == True]) * 100
    incorrect_pct_3 = len(df[(df['correct'] == False) & (df['change_3_errors'] < 0)]) / len(df[df['correct'] == False]) * 100
    incorrect_pct_6 = len(df[(df['correct'] == False) & (df['change_6_errors'] < 0)]) / len(df[df['correct'] == False]) * 100
    
    bars1 = ax2.bar(x - width/2, [correct_pct_3, incorrect_pct_3], width, label='3 Errors', alpha=0.8, color='skyblue')
    bars2 = ax2.bar(x + width/2, [correct_pct_6, incorrect_pct_6], width, label='6 Errors', alpha=0.8, color='lightcoral')
    
    ax2.set_xlabel('Answer Type')
    ax2.set_ylabel('% with Decreased Confidence')
    ax2.set_title('Percentage of Samples with Confidence Decrease')
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax2.annotate(f'{height:.1f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom',
                        fontsize=10, fontweight='bold')
    
    # 3. Direct comparison scatter plot
    colors = ['green' if correct else 'red' for correct in df['correct']]
    ax3.scatter(df['change_3_errors'], df['change_6_errors'], c=colors, alpha=0.6, s=50)
    ax3.plot([-0.6, 0.3], [-0.6, 0.3], 'k--', alpha=0.7, label='Equal change line')
    ax3.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
    ax3.axvline(x=0, color='gray', linestyle='-', alpha=0.5)
    ax3.set_xlabel('Confidence Change (3 errors)')
    ax3.set_ylabel('Confidence Change (6 errors)')
    ax3.set_title('Direct Comparison: 3 vs 6 Errors Effect')
    ax3.legend(['Equal change', 'Correct answers', 'Incorrect answers'])
    ax3.grid(True, alpha=0.3)
    
    # 4. Distribution comparison
    ax4.hist(df['change_3_errors'], bins=20, alpha=0.7, label='3 errors', density=True, color='skyblue')
    ax4.hist(df['change_6_errors'], bins=20, alpha=0.7, label='6 errors', density=True, color='lightcoral')
    ax4.axvline(x=0, color='red', linestyle='--', alpha=0.7)
    ax4.axvline(x=df['change_3_errors'].mean(), color='blue', linestyle='-', alpha=0.7, label='3-error mean')
    ax4.axvline(x=df['change_6_errors'].mean(), color='red', linestyle='-', alpha=0.7, label='6-error mean')
    ax4.set_xlabel('Confidence Change')
    ax4.set_ylabel('Density')
    ax4.set_title('Distribution of Confidence Changes')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('key_insights_confidence_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print summary insights
    print(f"\n KEY FINDINGS SUMMARY")
    print("=" * 60)
    print(f"COUNTER-INTUITIVE RESULT: More errors ≠ More confidence drop")
    print(f"• 3 errors: {df['change_3_errors'].mean():.3f} average change")
    print(f"• 6 errors: {df['change_6_errors'].mean():.3f} average change")
    print()
    print(f"ANSWER CORRECTNESS MATTERS:")
    print(f"• For CORRECT answers: 6 errors cause more confidence drop")
    print(f"- 3 errors: {correct_3:.3f} avg change ({correct_pct_3:.1f}% decreased)")
    print(f"- 6 errors: {correct_6:.3f} avg change ({correct_pct_6:.1f}% decreased)")
    print()
    print(f"• For INCORRECT answers: 3 errors cause more confidence drop")
    print(f"- 3 errors: {incorrect_3:.3f} avg change ({incorrect_pct_3:.1f}% decreased)")
    print(f"- 6 errors: {incorrect_6:.3f} avg change ({incorrect_pct_6:.1f}% decreased)")
    print()
    print(f"IMPLICATIONS:")
    print(f"• The model may be more sensitive to a few well-placed errors")
    print(f"• Error quality/placement may matter more than quantity")
    print(f"• Different error patterns affect correct vs incorrect reasoning differently")

if __name__ == "__main__":
    import os
    if not os.path.exists('data/structured_results.jsonl'):
        print(f"Error: Please run this script from the confidinterp directory")
        exit(1)
    
    create_key_insights_visualization()