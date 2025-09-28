#!/usr/bin/env python3
"""
Analyze correlation between 3 and 6 logical error effects on the same samples
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
from collections import Counter

def load_jsonl(file_path):
    """Load JSONL file into a list of dictionaries"""
    samples = []
    with open(file_path, 'r') as f:
        for line in f:
            samples.append(json.loads(line))
    return samples

def extract_base_id(sample_id):
    """Extract base ID from sample ID (e.g., 'sample_000_with_errors' -> 'sample_000')"""
    if '_with_errors' in sample_id:
        return sample_id.replace('_with_errors', '')
    return sample_id

def categorize_change(change):
    """Categorize confidence change into negative, unchanged, positive"""
    if change < 0:
        return 'negative'
    elif change == 0:
        return 'unchanged'
    else:
        return 'positive'

def analyze_correlation():
    """Analyze correlation between 3 and 6 logical error effects"""
    
    print(f"Loading datasets...")
    original_samples = load_jsonl('data/structured_results.jsonl')
    samples_3_errors = load_jsonl('data/structured_results_with_errors.jsonl')
    samples_6_errors = load_jsonl('data/structured_results_with_6_errors.jsonl')
    
    print(f"Loaded {len(original_samples)} original samples")
    print(f"Loaded {len(samples_3_errors)} samples with 3 errors")
    print(f"Loaded {len(samples_6_errors)} samples with 6 errors")
    
    # Create dictionaries for quick lookup
    original_dict = {sample['id']: sample for sample in original_samples}
    samples_3_dict = {extract_base_id(sample['id']): sample for sample in samples_3_errors}
    samples_6_dict = {extract_base_id(sample['id']): sample for sample in samples_6_errors}
    
    # Find samples that exist in both 3 and 6 error datasets
    common_ids = set(samples_3_dict.keys()) & set(samples_6_dict.keys())
    print(f"Found {len(common_ids)} samples present in both datasets")
    
    # Analyze matched samples
    matched_data = []
    
    for sample_id in common_ids:
        if sample_id in original_dict:
            original = original_dict[sample_id]
            sample_3 = samples_3_dict[sample_id]
            sample_6 = samples_6_dict[sample_id]
            
            change_3 = sample_3['confidence'] - original['confidence']
            change_6 = sample_6['confidence'] - original['confidence']
            
            matched_data.append({
                'id': sample_id,
                'original_confidence': original['confidence'],
                'change_3': change_3,
                'change_6': change_6,
                'category_3': categorize_change(change_3),
                'category_6': categorize_change(change_6),
                'correct': original['correct']
            })
    
    df = pd.DataFrame(matched_data)
    
    print(f"\n CORRELATION ANALYSIS FOR {len(df)} MATCHED SAMPLES")
    print("=" * 70)
    
    # Calculate correlations
    pearson_corr, pearson_p = pearsonr(df['change_3'], df['change_6'])
    spearman_corr, spearman_p = spearmanr(df['change_3'], df['change_6'])
    
    print(f"\n NUMERICAL CORRELATIONS:")
    print(f"Pearson correlation: {pearson_corr:.4f} (p-value: {pearson_p:.4f})")
    print(f"Spearman correlation: {spearman_corr:.4f} (p-value: {spearman_p:.4f})")
    
    # Create contingency table for categorical analysis
    contingency = pd.crosstab(df['category_3'], df['category_6'], margins=True)
    print(f"\n CONTINGENCY TABLE (3 errors vs 6 errors):")
    print(contingency)
    
    # Calculate agreement statistics
    same_category = (df['category_3'] == df['category_6']).sum()
    agreement_rate = same_category / len(df)
    
    print(f"\n CATEGORICAL AGREEMENT:")
    print(f"Samples with same effect direction: {same_category}/{len(df)} ({agreement_rate:.1%})")
    
    # Detailed breakdown by category transitions
    print(f"\n🔄 CATEGORY TRANSITIONS:")
    transitions = df.groupby(['category_3', 'category_6']).size().reset_index(name='count')
    transitions['percentage'] = transitions['count'] / len(df) * 100
    
    for _, row in transitions.iterrows():
        print(f"{row['category_3']} → {row['category_6']}: {row['count']} samples ({row['percentage']:.1f}%)")
    
    # Analysis by correctness
    print(f"\n ANALYSIS BY ANSWER CORRECTNESS:")
    for correct in [True, False]:
        subset = df[df['correct'] == correct]
        if len(subset) > 0:
            correctness_label = "CORRECT answers" if correct else "INCORRECT answers"
            print(f"\n{correctness_label} ({len(subset)} samples):")
            
            # Correlations for this subset
            if len(subset) > 1:
                pearson_subset, _ = pearsonr(subset['change_3'], subset['change_6'])
                spearman_subset, _ = spearmanr(subset['change_3'], subset['change_6'])
                print(f"Pearson correlation:  {pearson_subset:.4f}")
                print(f"Spearman correlation: {spearman_subset:.4f}")
            
            # Agreement for this subset
            same_category_subset = (subset['category_3'] == subset['category_6']).sum()
            agreement_subset = same_category_subset / len(subset)
            print(f"Same direction agreement: {same_category_subset}/{len(subset)} ({agreement_subset:.1%})")
            
            # Category distribution
            print(f"Category distribution:")
            for cat in ['negative', 'unchanged', 'positive']:
                count_3 = (subset['category_3'] == cat).sum()
                count_6 = (subset['category_6'] == cat).sum()
                print(f"{cat}: 3-errors={count_3} ({count_3/len(subset):.1%}), 6-errors={count_6} ({count_6/len(subset):.1%})")
    
    # Create visualizations
    create_visualizations(df)
    
    # Save detailed results
    df.to_csv('data/logical_3vs6_correlation_analysis.csv', index=False)
    
    # Summary statistics
    print(f"\n SUMMARY INSIGHTS:")
    print(f"• Numerical correlation between 3 and 6 error effects: {pearson_corr:.3f}")
    print(f"• Categorical agreement rate: {agreement_rate:.1%}")
    
    # Most common transitions
    top_transitions = transitions.nlargest(3, 'count')
    print(f"• Most common transitions:")
    for _, row in top_transitions.iterrows():
        print(f"- {row['category_3']} → {row['category_6']}: {row['count']} samples ({row['percentage']:.1f}%)")
    
    return df, contingency

def create_visualizations(df):
    """Create visualizations for the correlation analysis"""
    
    plt.style.use('default')
    sns.set_palette("Set2")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Scatter plot of confidence changes
    ax1 = axes[0, 0]
    colors = ['green' if correct else 'red' for correct in df['correct']]
    ax1.scatter(df['change_3'], df['change_6'], c=colors, alpha=0.6, s=50)
    ax1.plot([-0.6, 0.6], [-0.6, 0.6], 'k--', alpha=0.7, label='Perfect correlation')
    ax1.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
    ax1.axvline(x=0, color='gray', linestyle='-', alpha=0.5)
    ax1.set_xlabel('Confidence Change (3 errors)')
    ax1.set_ylabel('Confidence Change (6 errors)')
    ax1.set_title('Confidence Changes: 3 vs 6 Logical Errors')
    ax1.grid(True, alpha=0.3)
    ax1.legend(['Perfect correlation', 'Correct answers', 'Incorrect answers'])
    
    # Add correlation coefficient to the plot
    pearson_corr, _ = pearsonr(df['change_3'], df['change_6'])
    ax1.text(0.05, 0.95, f'r = {pearson_corr:.3f}', transform=ax1.transAxes, 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 2. Contingency heatmap
    ax2 = axes[0, 1]
    contingency_no_margins = pd.crosstab(df['category_3'], df['category_6'])
    sns.heatmap(contingency_no_margins, annot=True, fmt='d', cmap='Blues', ax=ax2)
    ax2.set_title('Category Transition Heatmap')
    ax2.set_xlabel('6 Errors Effect')
    ax2.set_ylabel('3 Errors Effect')
    
    # 3. Agreement by correctness
    ax3 = axes[1, 0]
    agreement_data = []
    for correct in [True, False]:
        subset = df[df['correct'] == correct]
        same_category = (subset['category_3'] == subset['category_6']).sum()
        agreement_rate = same_category / len(subset) if len(subset) > 0 else 0
        agreement_data.append(agreement_rate * 100)
    
    bars = ax3.bar(['Correct Answers', 'Incorrect Answers'], agreement_data, 
                   color=['green', 'red'], alpha=0.7)
    ax3.set_ylabel('Agreement Rate (%)')
    ax3.set_title('Categorical Agreement by Answer Correctness')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, value in zip(bars, agreement_data):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{value:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # 4. Distribution comparison
    ax4 = axes[1, 1]
    categories = ['negative', 'unchanged', 'positive']
    counts_3 = [sum(df['category_3'] == cat) for cat in categories]
    counts_6 = [sum(df['category_6'] == cat) for cat in categories]
    
    x = np.arange(len(categories))
    width = 0.35
    
    ax4.bar(x - width/2, counts_3, width, label='3 errors', alpha=0.8)
    ax4.bar(x + width/2, counts_6, width, label='6 errors', alpha=0.8)
    
    ax4.set_xlabel('Effect Category')
    ax4.set_ylabel('Number of Samples')
    ax4.set_title('Distribution of Effects: 3 vs 6 Errors')
    ax4.set_xticks(x)
    ax4.set_xticklabels(categories)
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for i, (v3, v6) in enumerate(zip(counts_3, counts_6)):
        ax4.text(i - width/2, v3 + 0.5, str(v3), ha='center', va='bottom', fontweight='bold')
        ax4.text(i + width/2, v6 + 0.5, str(v6), ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('figures/logical_3vs6_correlation_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Correlation analysis visualization saved as 'logical_3vs6_correlation_analysis.png'")

if __name__ == "__main__":
    # Ensure we're in the right directory
    import os
    if not os.path.exists('data/structured_results.jsonl'):
        print(f"Error: Please run this script from the confidinterp directory")
        exit(1)
    
    df, contingency = analyze_correlation()
    
    print(f"\n Correlation analysis complete! Analyzed {len(df)} matched samples.")
    print(f"Check the generated visualization and CSV file for detailed results.")