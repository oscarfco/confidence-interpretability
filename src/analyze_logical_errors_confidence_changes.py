#!/usr/bin/env python3
"""
Comprehensive analysis and visualization of confidence changes between 3-error and 6-error datasets
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter
import pandas as pd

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

def analyze_confidence_changes():
    """Main analysis function"""
    
    # Load datasets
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
    
    # Analyze confidence changes
    results_3_errors = []
    results_6_errors = []
    
    print(f"\n Analyzing confidence changes...")
    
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
    
    # Combine results for analysis
    all_results = results_3_errors + results_6_errors
    df = pd.DataFrame(all_results)
    
    # Calculate statistics
    print(f"\n COMPREHENSIVE STATISTICS")
    print("=" * 60)
    
    # Overall stats
    print(f"\n OVERALL STATISTICS:")
    for error_count in [3, 6]:
        subset = df[df['error_count'] == error_count]
        avg_change = subset['change'].mean()
        decreased = len(subset[subset['change'] < 0])
        increased = len(subset[subset['change'] > 0])
        unchanged = len(subset[subset['change'] == 0])
        
        print(f"\n{error_count} Errors:")
        print(f"• Average confidence change: {avg_change:.3f}")
        print(f"• Samples with decreased confidence: {decreased}/{len(subset)} ({decreased/len(subset)*100:.1f}%)")
        print(f"• Samples with increased confidence: {increased}/{len(subset)} ({increased/len(subset)*100:.1f}%)")
        print(f"• Samples with unchanged confidence: {unchanged}/{len(subset)} ({unchanged/len(subset)*100:.1f}%)")
        
        # Calculate average change for only those that changed
        changed_samples = subset[subset['change'] != 0]
        if len(changed_samples) > 0:
            avg_change_for_changed = changed_samples['change'].mean()
            print(f"• Average change for those that changed: {avg_change_for_changed:.3f} (n={len(changed_samples)})")
        else:
            print(f"• Average change for those that changed: N/A (no samples changed)")
    
    # Stats by correctness
    print(f"\n STATISTICS BY ANSWER CORRECTNESS:")
    for correct in [True, False]:
        correctness_label = "CORRECT answers" if correct else "INCORRECT answers"
        print(f"\n{correctness_label}:")
        
        for error_count in [3, 6]:
            subset = df[(df['error_count'] == error_count) & (df['correct'] == correct)]
            if len(subset) > 0:
                avg_change = subset['change'].mean()
                decreased = len(subset[subset['change'] < 0])
                increased = len(subset[subset['change'] > 0])
                unchanged = len(subset[subset['change'] == 0])
                
                print(f"{error_count} Errors ({len(subset)} samples):")
                print(f"• Average confidence change: {avg_change:.3f}")
                print(f"• Decreased: {decreased} ({decreased/len(subset)*100:.1f}%)")
                print(f"• Increased: {increased} ({increased/len(subset)*100:.1f}%)")
                print(f"• Unchanged: {unchanged} ({unchanged/len(subset)*100:.1f}%)")
                
                # Calculate average change for only those that changed
                changed_samples = subset[subset['change'] != 0]
                if len(changed_samples) > 0:
                    avg_change_for_changed = changed_samples['change'].mean()
                    print(f"• Average change for those that changed: {avg_change_for_changed:.3f} (n={len(changed_samples)})")
                else:
                    print(f"• Average change for those that changed: N/A (no changes)")
    
    # Create visualizations
    print("\n🎨 Creating visualizations...")
    create_visualizations(df)
    
    # Print some examples
    print(f"\n EXAMPLE CONFIDENCE CHANGES:")
    print("=" * 60)
    
    # Show largest decreases for each error count
    for error_count in [3, 6]:
        subset = df[df['error_count'] == error_count]
        largest_decreases = subset.nsmallest(5, 'change')
        
        print(f"\nLargest confidence decreases with {error_count} errors:")
        for _, row in largest_decreases.iterrows():
            correctness = "✓" if row['correct'] else "✗"
            print(f"  {row['id']}: {row['original_confidence']:.2f} → {row['new_confidence']:.2f} "
                  f"(Δ{row['change']:+.3f}) {correctness}")
    
    return df

def create_visualizations(df):
    """Create comprehensive visualizations"""
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create a large figure with multiple subplots
    fig = plt.figure(figsize=(24, 20))
    
    # 1. Frequency of confidence change directions (NEW)
    plt.subplot(4, 3, 1)
    
    # Count samples by change direction for each error count
    change_categories = ['Decreased', 'Unchanged', 'Increased']
    counts_3 = []
    counts_6 = []
    
    for error_count, counts_list in [(3, counts_3), (6, counts_6)]:
        subset = df[df['error_count'] == error_count]
        decreased = len(subset[subset['change'] < 0])
        unchanged = len(subset[subset['change'] == 0])
        increased = len(subset[subset['change'] > 0])
        counts_list.extend([decreased, unchanged, increased])
    
    x = np.arange(len(change_categories))
    width = 0.35
    
    plt.bar(x - width/2, counts_3, width, label='3 errors', alpha=0.8, color='skyblue')
    plt.bar(x + width/2, counts_6, width, label='6 errors', alpha=0.8, color='lightcoral')
    
    plt.xlabel('Confidence Change Direction')
    plt.ylabel('Number of Samples')
    plt.title('Frequency of Confidence Change Directions')
    plt.xticks(x, change_categories)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, (v3, v6) in enumerate(zip(counts_3, counts_6)):
        plt.text(i - width/2, v3 + 0.5, str(v3), ha='center', va='bottom', fontweight='bold')
        plt.text(i + width/2, v6 + 0.5, str(v6), ha='center', va='bottom', fontweight='bold')
    
    # 2. Confidence change distributions by error count
    plt.subplot(4, 3, 2)
    for error_count in [3, 6]:
        subset = df[df['error_count'] == error_count]
        plt.hist(subset['change'], bins=30, alpha=0.7, label=f'{error_count} errors', density=True)
    plt.axvline(x=0, color='red', linestyle='--', alpha=0.7)
    plt.xlabel('Confidence Change')
    plt.ylabel('Density')
    plt.title('Distribution of Confidence Changes')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 3. Box plot of confidence changes by error count
    plt.subplot(4, 3, 3)
    data_to_plot = [df[df['error_count'] == 3]['change'], df[df['error_count'] == 6]['change']]
    box_plot = plt.boxplot(data_to_plot, labels=['3 errors', '6 errors'], patch_artist=True)
    colors = ['lightblue', 'lightcoral']
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
    plt.axhline(y=0, color='red', linestyle='--', alpha=0.7)
    plt.ylabel('Confidence Change')
    plt.title('Confidence Change Distribution by Error Count')
    plt.grid(True, alpha=0.3)
    
    # 4. Confidence changes by correctness
    plt.subplot(4, 3, 4)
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
    plt.title('Average Confidence Change by Correctness')
    plt.xticks(x, labels)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 5. Scatter plot: Original vs New confidence (3 errors)
    plt.subplot(4, 3, 5)
    subset_3 = df[df['error_count'] == 3]
    colors = ['green' if correct else 'red' for correct in subset_3['correct']]
    plt.scatter(subset_3['original_confidence'], subset_3['new_confidence'], 
                c=colors, alpha=0.6, s=50)
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.7, label='No change line')
    plt.xlabel('Original Confidence')
    plt.ylabel('New Confidence (3 errors)')
    plt.title('Original vs New Confidence (3 errors)')
    plt.legend(['No change', 'Correct', 'Incorrect'])
    plt.grid(True, alpha=0.3)
    
    # 6. Scatter plot: Original vs New confidence (6 errors)
    plt.subplot(4, 3, 6)
    subset_6 = df[df['error_count'] == 6]
    colors = ['green' if correct else 'red' for correct in subset_6['correct']]
    plt.scatter(subset_6['original_confidence'], subset_6['new_confidence'], 
                c=colors, alpha=0.6, s=50)
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.7, label='No change line')
    plt.xlabel('Original Confidence')
    plt.ylabel('New Confidence (6 errors)')
    plt.title('Original vs New Confidence (6 errors)')
    plt.legend(['No change', 'Correct', 'Incorrect'])
    plt.grid(True, alpha=0.3)
    
    # 7. Direct comparison of confidence changes
    plt.subplot(4, 3, 7)
    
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
    plt.xlabel('Confidence Change (3 errors)')
    plt.ylabel('Confidence Change (6 errors)')
    plt.title('Direct Comparison: 3 vs 6 Errors')
    plt.legend(['Equal change', 'Correct', 'Incorrect'])
    plt.grid(True, alpha=0.3)
    
    # 8. Percentage of samples with decreased confidence
    plt.subplot(4, 3, 8)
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
    
    plt.bar(x - width/2, percentages_3, width, label='3 errors', alpha=0.8)
    plt.bar(x + width/2, percentages_6, width, label='6 errors', alpha=0.8)
    
    plt.xlabel('Answer Correctness')
    plt.ylabel('% with Decreased Confidence')
    plt.title('Percentage of Samples with Decreased Confidence')
    plt.xticks(x, categories)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 9. Average absolute confidence change
    plt.subplot(4, 3, 9)
    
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
    
    plt.bar(x - width/2, abs_changes_3, width, label='3 errors', alpha=0.8)
    plt.bar(x + width/2, abs_changes_6, width, label='6 errors', alpha=0.8)
    
    plt.xlabel('Answer Correctness')
    plt.ylabel('Average Absolute Confidence Change')
    plt.title('Average Absolute Confidence Change')
    plt.xticks(x, categories)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 10. Confidence change ranges
    plt.subplot(4, 3, 10)
    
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
    
    plt.bar(x - width/2, counts_3, width, label='3 errors', alpha=0.8)
    plt.bar(x + width/2, counts_6, width, label='6 errors', alpha=0.8)
    
    plt.xlabel('Confidence Change Range')
    plt.ylabel('Number of Samples')
    plt.title('Distribution of Confidence Change Ranges')
    plt.xticks(x, labels, rotation=45, ha='right')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 11. Percentage breakdown of change directions (3 errors)
    plt.subplot(4, 3, 11)
    
    # Calculate percentages for 3 errors
    subset = df[df['error_count'] == 3]
    total = len(subset)
    decreased_pct = len(subset[subset['change'] < 0]) / total * 100
    unchanged_pct = len(subset[subset['change'] == 0]) / total * 100
    increased_pct = len(subset[subset['change'] > 0]) / total * 100
    
    plt.pie([decreased_pct, unchanged_pct, increased_pct], 
           labels=['Decreased', 'Unchanged', 'Increased'],
           autopct='%1.1f%%', startangle=90,
           colors=['lightcoral', 'lightgray', 'lightgreen'])
    plt.title(f'3 Errors: Change Direction Distribution\n(n={total})')
        
    # 12. Summary statistics table (as text)
    plt.subplot(4, 3, 12)
    plt.axis('off')
    
    # Create summary statistics
    stats_text = []
    stats_text.append("SUMMARY STATISTICS\n" + "="*30)
    
    for error_count in [3, 6]:
        subset = df[df['error_count'] == error_count]
        avg_change = subset['change'].mean()
        std_change = subset['change'].std()
        min_change = subset['change'].min()
        max_change = subset['change'].max()
        
        stats_text.append(f"\n{error_count} ERRORS ({len(subset)} samples):")
        stats_text.append(f"  Mean: {avg_change:.3f}")
        stats_text.append(f"  Std:  {std_change:.3f}")
        stats_text.append(f"  Min:  {min_change:.3f}")
        stats_text.append(f"  Max:  {max_change:.3f}")
        
        # Count by direction
        decreased = len(subset[subset['change'] < 0])
        unchanged = len(subset[subset['change'] == 0])
        increased = len(subset[subset['change'] > 0])
        
        stats_text.append(f"  ↓: {decreased} ({decreased/len(subset)*100:.1f}%)")
        stats_text.append(f"  =: {unchanged} ({unchanged/len(subset)*100:.1f}%)")
        stats_text.append(f"  ↑: {increased} ({increased/len(subset)*100:.1f}%)")
        
        # Add average change for those that changed
        changed_samples = subset[subset['change'] != 0]
        if len(changed_samples) > 0:
            avg_change_for_changed = changed_samples['change'].mean()
            stats_text.append(f"  Avg Δ (changed): {avg_change_for_changed:.3f}")
        else:
            stats_text.append(f"  Avg Δ (changed): N/A")
    
    plt.text(0.05, 0.95, '\n'.join(stats_text), transform=plt.gca().transAxes, 
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('/home/ubuntu/ray/confidinterp/figures/confidence_analysis_comprehensive.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Comprehensive visualization saved as 'confidence_analysis_comprehensive.png'")

if __name__ == "__main__":
    # Ensure we're in the right directory
    import os
    if not os.path.exists('data/structured_results.jsonl'):
        print(f"Error: Please run this script from the confidinterp directory")
        exit(1)
    
    df = analyze_confidence_changes()
    
    print(f"\n Analysis complete! Processed {len(df)} total samples across both error conditions.")
    print(f"Check the generated visualization for detailed insights.")