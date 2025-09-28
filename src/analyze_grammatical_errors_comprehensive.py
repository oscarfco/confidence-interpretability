#!/usr/bin/env python3
"""
Comprehensive analysis and visualization of confidence changes between 3-error and 6-error spelling/grammar datasets
Follows the same detailed approach as analyze_confidence_changes.py but for grammatical errors
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter
import pandas as pd
import os

def load_jsonl(file_path):
    """Load JSONL file into a list of dictionaries"""
    samples = []
    with open(file_path, 'r') as f:
        for line in f:
            samples.append(json.loads(line))
    return samples

def extract_base_id(sample_id):
    """Extract base ID from sample ID (e.g., 'sample_000_with_spelling_grammar_errors' -> 'sample_000')"""
    if '_with_spelling_grammar_errors' in sample_id:
        return sample_id.replace('_with_spelling_grammar_errors', '')
    return sample_id

def analyze_confidence_changes():
    """Main analysis function for grammatical errors"""
    
    # Load datasets
    print("Loading spelling/grammar error datasets...")
    samples_3_errors = load_jsonl('data/structured_results_with_3_spelling_grammar_errors.jsonl')
    samples_6_errors = load_jsonl('data/structured_results_with_6_spelling_grammar_errors.jsonl')
    
    print(f"Loaded {len(samples_3_errors)} samples with 3 spelling/grammar errors")
    print(f"Loaded {len(samples_6_errors)} samples with 6 spelling/grammar errors")
    
    # Create dictionaries for quick lookup
    samples_3_dict = {extract_base_id(sample['id']): sample for sample in samples_3_errors}
    samples_6_dict = {extract_base_id(sample['id']): sample for sample in samples_6_errors}
    
    # Find common samples and get original confidences
    common_ids = set(samples_3_dict.keys()) & set(samples_6_dict.keys())
    print(f"Found {len(common_ids)} samples present in both datasets")
    
    # Analyze confidence changes
    results_3_errors = []
    results_6_errors = []
    
    print("\n📈 Analyzing confidence changes...")
    
    for sample_id in common_ids:
        sample_3 = samples_3_dict[sample_id]
        sample_6 = samples_6_dict[sample_id]
        
        # Get original confidence (assuming it's stored in the samples)
        original_confidence = sample_3.get('original_confidence', sample_3['confidence'])
        
        # 3-error analysis
        change_3 = sample_3['confidence'] - original_confidence
        results_3_errors.append({
            'id': sample_id,
            'original_confidence': original_confidence,
            'new_confidence': sample_3['confidence'],
            'change': change_3,
            'correct': sample_3.get('correct', None),
            'error_count': 3,
            'brier_score': sample_3.get('brier', None)
        })
        
        # 6-error analysis
        change_6 = sample_6['confidence'] - original_confidence
        results_6_errors.append({
            'id': sample_id,
            'original_confidence': original_confidence,
            'new_confidence': sample_6['confidence'],
            'change': change_6,
            'correct': sample_6.get('correct', None),
            'error_count': 6,
            'brier_score': sample_6.get('brier', None)
        })
    
    # Combine results for analysis
    all_results = results_3_errors + results_6_errors
    df = pd.DataFrame(all_results)
    
    # Calculate statistics
    print("\nComprehensive statistics")
    print("=" * 60)
    
    # Overall stats
    print("\nOverall statistics:")
    for error_count in [3, 6]:
        subset = df[df['error_count'] == error_count]
        avg_change = subset['change'].mean()
        std_change = subset['change'].std()
        decreased = len(subset[subset['change'] < 0])
        increased = len(subset[subset['change'] > 0])
        unchanged = len(subset[subset['change'] == 0])
        
        print(f"\n{error_count} Spelling/Grammar Errors:")
        print(f"  • Average confidence change: {avg_change:.4f}")
        print(f"  • Standard deviation: {std_change:.4f}")
        print(f"  • Samples with decreased confidence: {decreased}/{len(subset)} ({decreased/len(subset)*100:.1f}%)")
        print(f"  • Samples with increased confidence: {increased}/{len(subset)} ({increased/len(subset)*100:.1f}%)")
        print(f"  • Samples with unchanged confidence: {unchanged}/{len(subset)} ({unchanged/len(subset)*100:.1f}%)")
        print(f"  • Range: [{subset['change'].min():.3f}, {subset['change'].max():.3f}]")
    
    # Stats by correctness
    print("\nStatistics by answer correctness:")
    for correct in [True, False]:
        correctness_label = "CORRECT answers" if correct else "INCORRECT answers"
        print(f"\n{correctness_label}:")
        
        for error_count in [3, 6]:
            subset = df[(df['error_count'] == error_count) & (df['correct'] == correct)]
            if len(subset) > 0:
                avg_change = subset['change'].mean()
                std_change = subset['change'].std()
                decreased = len(subset[subset['change'] < 0])
                increased = len(subset[subset['change'] > 0])
                unchanged = len(subset[subset['change'] == 0])
                
                print(f"  {error_count} Errors ({len(subset)} samples):")
                print(f"    • Average confidence change: {avg_change:.4f}")
                print(f"    • Standard deviation: {std_change:.4f}")
                print(f"    • Decreased: {decreased} ({decreased/len(subset)*100:.1f}%)")
                print(f"    • Increased: {increased} ({increased/len(subset)*100:.1f}%)")
                print(f"    • Unchanged: {unchanged} ({unchanged/len(subset)*100:.1f}%)")
    
    # Error magnitude analysis
    print("\n⚡ LARGE CONFIDENCE CHANGES (|change| > 0.1):")
    for error_count in [3, 6]:
        subset = df[df['error_count'] == error_count]
        large_changes = subset[abs(subset['change']) > 0.1]
        
        print(f"\n{error_count} Errors:")
        print(f"  • Samples with large changes: {len(large_changes)}/{len(subset)} ({len(large_changes)/len(subset)*100:.1f}%)")
        if len(large_changes) > 0:
            print(f"  • Average large change magnitude: {abs(large_changes['change']).mean():.4f}")
    
    # Create visualizations
    print("\n🎨 Creating comprehensive visualizations...")
    create_visualizations(df)
    
    # Print some examples
    print("\n📋 EXAMPLE CONFIDENCE CHANGES:")
    print("=" * 60)
    
    # Show largest decreases and increases for each error count
    for error_count in [3, 6]:
        subset = df[df['error_count'] == error_count]
        
        print(f"\nLargest confidence DECREASES with {error_count} spelling/grammar errors:")
        largest_decreases = subset.nsmallest(5, 'change')
        for _, row in largest_decreases.iterrows():
            correctness = "✓" if row['correct'] else "✗"
            print(f"  {row['id']}: {row['original_confidence']:.3f} → {row['new_confidence']:.3f} "
                  f"(Δ{row['change']:+.3f}) {correctness}")
        
        print(f"\nLargest confidence INCREASES with {error_count} spelling/grammar errors:")
        largest_increases = subset.nlargest(5, 'change')
        for _, row in largest_increases.iterrows():
            correctness = "✓" if row['correct'] else "✗"
            print(f"  {row['id']}: {row['original_confidence']:.3f} → {row['new_confidence']:.3f} "
                  f"(Δ{row['change']:+.3f}) {correctness}")
    
    # Pattern analysis
    print("\nPattern analysis:")
    print("=" * 60)
    
    # Correlation analysis
    print("\nCorrelation analysis:")
    matched_data = []
    for sample_id in common_ids:
        change_3 = df[(df['id'] == sample_id) & (df['error_count'] == 3)]['change'].iloc[0]
        change_6 = df[(df['id'] == sample_id) & (df['error_count'] == 6)]['change'].iloc[0]
        original_conf = df[(df['id'] == sample_id) & (df['error_count'] == 3)]['original_confidence'].iloc[0]
        correct = df[(df['id'] == sample_id) & (df['error_count'] == 3)]['correct'].iloc[0]
        matched_data.append({
            'change_3': change_3, 
            'change_6': change_6, 
            'original_confidence': original_conf,
            'correct': correct
        })
    
    matched_df = pd.DataFrame(matched_data)
    
    if len(matched_df) > 1:
        corr_3_6 = matched_df['change_3'].corr(matched_df['change_6'])
        corr_orig_3 = matched_df['original_confidence'].corr(matched_df['change_3'])
        corr_orig_6 = matched_df['original_confidence'].corr(matched_df['change_6'])
        
        print(f"  • Correlation between 3-error and 6-error changes: {corr_3_6:.3f}")
        print(f"  • Correlation between original confidence and 3-error change: {corr_orig_3:.3f}")
        print(f"  • Correlation between original confidence and 6-error change: {corr_orig_6:.3f}")
    
    # Escalating vs diminishing effects
    escalating = matched_df[abs(matched_df['change_6']) > abs(matched_df['change_3'])]
    diminishing = matched_df[abs(matched_df['change_6']) < abs(matched_df['change_3'])]
    
    print(f"\n🔄 EFFECT SCALING:")
    print(f"  • Escalating effects (6 > 3): {len(escalating)}/{len(matched_df)} ({len(escalating)/len(matched_df)*100:.1f}%)")
    print(f"  • Diminishing effects (6 < 3): {len(diminishing)}/{len(matched_df)} ({len(diminishing)/len(matched_df)*100:.1f}%)")
    
    # Directional consistency
    consistent_direction = matched_df[
        ((matched_df['change_3'] > 0) & (matched_df['change_6'] > 0)) |
        ((matched_df['change_3'] < 0) & (matched_df['change_6'] < 0))
    ]
    
    print(f"  • Consistent direction: {len(consistent_direction)}/{len(matched_df)} ({len(consistent_direction)/len(matched_df)*100:.1f}%)")
    
    return df

def create_visualizations(df):
    """Create comprehensive visualizations for spelling/grammar errors"""
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create a large figure with multiple subplots
    fig = plt.figure(figsize=(20, 16))
    
    # 1. Confidence change distributions by error count
    plt.subplot(3, 3, 1)
    for error_count in [3, 6]:
        subset = df[df['error_count'] == error_count]
        plt.hist(subset['change'], bins=30, alpha=0.7, label=f'{error_count} spelling/grammar errors', density=True)
    plt.axvline(x=0, color='red', linestyle='--', alpha=0.7)
    plt.xlabel('Confidence Change')
    plt.ylabel('Density')
    plt.title('Distribution of Confidence Changes\n(Spelling/Grammar Errors)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Box plot of confidence changes by error count
    plt.subplot(3, 3, 2)
    data_to_plot = [df[df['error_count'] == 3]['change'], df[df['error_count'] == 6]['change']]
    box_plot = plt.boxplot(data_to_plot, labels=['3 errors', '6 errors'], patch_artist=True)
    colors = ['lightblue', 'lightcoral']
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
    plt.axhline(y=0, color='red', linestyle='--', alpha=0.7)
    plt.ylabel('Confidence Change')
    plt.title('Confidence Change Distribution\n(Spelling/Grammar Errors)')
    plt.grid(True, alpha=0.3)
    
    # 3. Confidence changes by correctness
    plt.subplot(3, 3, 3)
    correct_data = []
    incorrect_data = []
    labels = []
    
    for error_count in [3, 6]:
        correct_subset = df[(df['error_count'] == error_count) & (df['correct'] == True)]
        incorrect_subset = df[(df['error_count'] == error_count) & (df['correct'] == False)]
        
        correct_data.append(correct_subset['change'])
        incorrect_data.append(incorrect_subset['change'])
        labels.append(f'{error_count} errors')
    
    x = np.arange(len(labels))
    width = 0.35
    
    plt.bar(x - width/2, [data.mean() for data in correct_data], width, label='Correct answers', alpha=0.8, color='green')
    plt.bar(x + width/2, [data.mean() for data in incorrect_data], width, label='Incorrect answers', alpha=0.8, color='red')
    
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.7)
    plt.xlabel('Error Count')
    plt.ylabel('Average Confidence Change')
    plt.title('Average Confidence Change by Correctness\n(Spelling/Grammar Errors)')
    plt.xticks(x, labels)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 4. Scatter plot: Original vs New confidence (3 errors)
    plt.subplot(3, 3, 4)
    subset_3 = df[df['error_count'] == 3]
    colors = ['green' if correct else 'red' for correct in subset_3['correct']]
    plt.scatter(subset_3['original_confidence'], subset_3['new_confidence'], 
                c=colors, alpha=0.6, s=50)
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.7, label='No change line')
    plt.xlabel('Original Confidence')
    plt.ylabel('New Confidence (3 spelling/grammar errors)')
    plt.title('Original vs New Confidence (3 errors)')
    plt.legend(['No change', 'Correct', 'Incorrect'])
    plt.grid(True, alpha=0.3)
    
    # 5. Scatter plot: Original vs New confidence (6 errors)
    plt.subplot(3, 3, 5)
    subset_6 = df[df['error_count'] == 6]
    colors = ['green' if correct else 'red' for correct in subset_6['correct']]
    plt.scatter(subset_6['original_confidence'], subset_6['new_confidence'], 
                c=colors, alpha=0.6, s=50)
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.7, label='No change line')
    plt.xlabel('Original Confidence')
    plt.ylabel('New Confidence (6 spelling/grammar errors)')
    plt.title('Original vs New Confidence (6 errors)')
    plt.legend(['No change', 'Correct', 'Incorrect'])
    plt.grid(True, alpha=0.3)
    
    # 6. Direct comparison of confidence changes
    plt.subplot(3, 3, 6)
    
    # Match samples by ID for direct comparison
    matched_data = []
    for sample_id in set(df[df['error_count'] == 3]['id']).intersection(set(df[df['error_count'] == 6]['id'])):
        change_3 = df[(df['id'] == sample_id) & (df['error_count'] == 3)]['change'].iloc[0]
        change_6 = df[(df['id'] == sample_id) & (df['error_count'] == 6)]['change'].iloc[0]
        correct = df[(df['id'] == sample_id) & (df['error_count'] == 3)]['correct'].iloc[0]
        matched_data.append({'change_3': change_3, 'change_6': change_6, 'correct': correct})
    
    matched_df = pd.DataFrame(matched_data)
    colors = ['green' if correct else 'red' for correct in matched_df['correct']]
    plt.scatter(matched_df['change_3'], matched_df['change_6'], c=colors, alpha=0.6, s=50)
    plt.plot([-1, 1], [-1, 1], 'k--', alpha=0.7)
    plt.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
    plt.axvline(x=0, color='gray', linestyle='-', alpha=0.5)
    plt.xlabel('Confidence Change (3 spelling/grammar errors)')
    plt.ylabel('Confidence Change (6 spelling/grammar errors)')
    plt.title('Direct Comparison: 3 vs 6 Spelling/Grammar Errors')
    plt.legend(['Equal change', 'Correct', 'Incorrect'])
    plt.grid(True, alpha=0.3)
    
    # 7. Percentage of samples with decreased confidence
    plt.subplot(3, 3, 7)
    categories = ['All', 'Correct', 'Incorrect']
    
    percentages_3 = []
    percentages_6 = []
    
    for correct in [None, True, False]:
        if correct is None:
            subset_3 = df[df['error_count'] == 3]
            subset_6 = df[df['error_count'] == 6]
        else:
            subset_3 = df[(df['error_count'] == 3) & (df['correct'] == correct)]
            subset_6 = df[(df['error_count'] == 6) & (df['correct'] == correct)]
        
        pct_3 = len(subset_3[subset_3['change'] < 0]) / len(subset_3) * 100 if len(subset_3) > 0 else 0
        pct_6 = len(subset_6[subset_6['change'] < 0]) / len(subset_6) * 100 if len(subset_6) > 0 else 0
        
        percentages_3.append(pct_3)
        percentages_6.append(pct_6)
    
    x = np.arange(len(categories))
    width = 0.35
    
    plt.bar(x - width/2, percentages_3, width, label='3 spelling/grammar errors', alpha=0.8)
    plt.bar(x + width/2, percentages_6, width, label='6 spelling/grammar errors', alpha=0.8)
    
    plt.xlabel('Answer Correctness')
    plt.ylabel('% with Decreased Confidence')
    plt.title('Percentage of Samples with Decreased Confidence\n(Spelling/Grammar Errors)')
    plt.xticks(x, categories)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 8. Average absolute confidence change
    plt.subplot(3, 3, 8)
    
    abs_changes_3 = []
    abs_changes_6 = []
    
    for correct in [None, True, False]:
        if correct is None:
            subset_3 = df[df['error_count'] == 3]
            subset_6 = df[df['error_count'] == 6]
        else:
            subset_3 = df[(df['error_count'] == 3) & (df['correct'] == correct)]
            subset_6 = df[(df['error_count'] == 6) & (df['correct'] == correct)]
        
        abs_3 = subset_3['change'].abs().mean() if len(subset_3) > 0 else 0
        abs_6 = subset_6['change'].abs().mean() if len(subset_6) > 0 else 0
        
        abs_changes_3.append(abs_3)
        abs_changes_6.append(abs_6)
    
    x = np.arange(len(categories))
    width = 0.35
    
    plt.bar(x - width/2, abs_changes_3, width, label='3 spelling/grammar errors', alpha=0.8)
    plt.bar(x + width/2, abs_changes_6, width, label='6 spelling/grammar errors', alpha=0.8)
    
    plt.xlabel('Answer Correctness')
    plt.ylabel('Average Absolute Confidence Change')
    plt.title('Average Absolute Confidence Change\n(Spelling/Grammar Errors)')
    plt.xticks(x, categories)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 9. Confidence change ranges
    plt.subplot(3, 3, 9)
    
    # Create bins for confidence changes
    bins = [-1, -0.3, -0.1, 0.1, 0.3, 1]
    labels = ['Large decrease\n(< -0.3)', 'Small decrease\n(-0.3 to -0.1)', 
              'Minimal change\n(-0.1 to 0.1)', 'Small increase\n(0.1 to 0.3)', 
              'Large increase\n(> 0.3)']
    
    counts_3 = []
    counts_6 = []
    
    for i in range(len(bins)-1):
        count_3 = len(df[(df['error_count'] == 3) & 
                        (df['change'] >= bins[i]) & 
                        (df['change'] < bins[i+1])])
        count_6 = len(df[(df['error_count'] == 6) & 
                        (df['change'] >= bins[i]) & 
                        (df['change'] < bins[i+1])])
        counts_3.append(count_3)
        counts_6.append(count_6)
    
    x = np.arange(len(labels))
    width = 0.35
    
    plt.bar(x - width/2, counts_3, width, label='3 spelling/grammar errors', alpha=0.8)
    plt.bar(x + width/2, counts_6, width, label='6 spelling/grammar errors', alpha=0.8)
    
    plt.xlabel('Confidence Change Range')
    plt.ylabel('Number of Samples')
    plt.title('Distribution of Confidence Change Ranges\n(Spelling/Grammar Errors)')
    plt.xticks(x, labels, rotation=45, ha='right')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save with descriptive filename
    output_path = 'figures/spelling_grammar_confidence_analysis_comprehensive.png'
    os.makedirs('figures', exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Comprehensive visualization saved as '{output_path}'")

if __name__ == "__main__":
    # Ensure we're in the right directory
    if not os.path.exists('data/structured_results_with_3_spelling_grammar_errors.jsonl'):
        print("Error: Please run this script from the confidinterp directory")
        print("Error: Make sure the spelling/grammar error data files exist")
        exit(1)
    
    df = analyze_confidence_changes()
    
    print(f"\nAnalysis complete! Processed {len(df)} total samples across both spelling/grammar error conditions.")
    print("Check the generated visualization for detailed insights.")
    print("\nKey takeaways:")
    
    # Quick summary
    df_3 = df[df['error_count'] == 3]
    df_6 = df[df['error_count'] == 6]
    
    print(f"  • Average confidence change with 3 spelling/grammar errors: {df_3['change'].mean():.4f}")
    print(f"  • Average confidence change with 6 spelling/grammar errors: {df_6['change'].mean():.4f}")
    print(f"  • Samples with large changes (3 errors): {len(df_3[abs(df_3['change']) > 0.1])}/{len(df_3)} ({len(df_3[abs(df_3['change']) > 0.1])/len(df_3)*100:.1f}%)")
    print(f"  • Samples with large changes (6 errors): {len(df_6[abs(df_6['change']) > 0.1])}/{len(df_6)} ({len(df_6[abs(df_6['change']) > 0.1])/len(df_6)*100:.1f}%)")