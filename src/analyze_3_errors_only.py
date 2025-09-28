#!/usr/bin/env python3
"""
Comprehensive analysis and visualization of confidence changes for 3-error dataset only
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
    """Extract base ID from sample ID (e.g., 'sample_000_with_errors' -> 'sample_000')"""
    if '_with_errors' in sample_id:
        return sample_id.replace('_with_errors', '')
    return sample_id

def analyze_confidence_changes():
    """Main analysis function for 3 errors only"""
    
    # Load datasets
    print(f"Loading datasets...")
    original_samples = load_jsonl('data/structured_results.jsonl')
    samples_3_errors = load_jsonl('data/structured_results_with_errors.jsonl')
    
    print(f"Loaded {len(original_samples)} original samples")
    print(f"Loaded {len(samples_3_errors)} samples with 3 errors")
    
    # Create dictionaries for quick lookup
    original_dict = {sample['id']: sample for sample in original_samples}
    samples_3_dict = {extract_base_id(sample['id']): sample for sample in samples_3_errors}
    
    # Analyze confidence changes for 3 errors
    results = []
    
    print(f"\n Analyzing confidence changes for 3 errors...")
    
    for sample_id in original_dict.keys():
        original = original_dict[sample_id]
        
        if sample_id in samples_3_dict:
            sample_3 = samples_3_dict[sample_id]
            change = sample_3['confidence'] - original['confidence']
            results.append({
                'id': sample_id,
                'original_confidence': original['confidence'],
                'new_confidence': sample_3['confidence'],
                'change': change,
                'correct': original['correct']
            })
    
    df = pd.DataFrame(results)
    
    # Calculate comprehensive statistics
    print(f"\n COMPREHENSIVE STATISTICS FOR 3 ERRORS")
    print("=" * 60)
    
    # Overall stats
    print(f"\n OVERALL STATISTICS:")
    avg_change = df['change'].mean()
    std_change = df['change'].std()
    min_change = df['change'].min()
    max_change = df['change'].max()
    
    decreased = len(df[df['change'] < 0])
    increased = len(df[df['change'] > 0])
    unchanged = len(df[df['change'] == 0])
    
    print(f"• Total samples: {len(df)}")
    print(f"• Average confidence change: {avg_change:.4f}")
    print(f"• Standard deviation: {std_change:.4f}")
    print(f"• Range: [{min_change:.3f}, {max_change:.3f}]")
    print(f"• Samples with decreased confidence: {decreased}/{len(df)} ({decreased/len(df)*100:.1f}%)")
    print(f"• Samples with increased confidence: {increased}/{len(df)} ({increased/len(df)*100:.1f}%)")
    print(f"• Samples with unchanged confidence: {unchanged}/{len(df)} ({unchanged/len(df)*100:.1f}%)")
    
    # Calculate average change for only those that changed
    changed_samples = df[df['change'] != 0]
    if len(changed_samples) > 0:
        avg_change_for_changed = changed_samples['change'].mean()
        print(f"• Average change for those that changed: {avg_change_for_changed:.4f} (n={len(changed_samples)})")
        
        # Breakdown by direction for those that changed
        decreased_changed = changed_samples[changed_samples['change'] < 0]
        increased_changed = changed_samples[changed_samples['change'] > 0]
        
        if len(decreased_changed) > 0:
            avg_decrease = decreased_changed['change'].mean()
            print(f"• Average decrease (when decreased): {avg_decrease:.4f} (n={len(decreased_changed)})")
        
        if len(increased_changed) > 0:
            avg_increase = increased_changed['change'].mean()
            print(f"• Average increase (when increased): {avg_increase:.4f} (n={len(increased_changed)})")
    else:
        print(f"• Average change for those that changed: N/A (no samples changed)")
    
    # Stats by correctness
    print(f"\n STATISTICS BY ANSWER CORRECTNESS:")
    for correct in [True, False]:
        correctness_label = "CORRECT answers" if correct else "INCORRECT answers"
        print(f"\n{correctness_label}:")
        
        subset = df[df['correct'] == correct]
        if len(subset) > 0:
            avg_change = subset['change'].mean()
            std_change = subset['change'].std()
            decreased = len(subset[subset['change'] < 0])
            increased = len(subset[subset['change'] > 0])
            unchanged = len(subset[subset['change'] == 0])
            
            print(f"• Total samples: {len(subset)}")
            print(f"• Average confidence change: {avg_change:.4f}")
            print(f"• Standard deviation: {std_change:.4f}")
            print(f"• Decreased: {decreased} ({decreased/len(subset)*100:.1f}%)")
            print(f"• Increased: {increased} ({increased/len(subset)*100:.1f}%)")
            print(f"• Unchanged: {unchanged} ({unchanged/len(subset)*100:.1f}%)")
            
            # Calculate average change for only those that changed
            changed_samples = subset[subset['change'] != 0]
            if len(changed_samples) > 0:
                avg_change_for_changed = changed_samples['change'].mean()
                print(f"• Average change for those that changed: {avg_change_for_changed:.4f} (n={len(changed_samples)})")
            else:
                print(f"• Average change for those that changed: N/A (no changes)")
    
    # Large changes analysis
    print("\n⚡ LARGE CONFIDENCE CHANGES (|change| > 0.1):")
    large_changes = df[abs(df['change']) > 0.1]
    print(f"• Samples with large changes: {len(large_changes)}/{len(df)} ({len(large_changes)/len(df)*100:.1f}%)")
    
    if len(large_changes) > 0:
        avg_large_change = large_changes['change'].mean()
        print(f"• Average large change: {avg_large_change:.4f}")
        
        large_decreases = large_changes[large_changes['change'] < -0.1]
        large_increases = large_changes[large_changes['change'] > 0.1]
        
        print(f"• Large decreases: {len(large_decreases)} samples")
        print(f"• Large increases: {len(large_increases)} samples")
        
        if len(large_decreases) > 0:
            print(f"• Average large decrease: {large_decreases['change'].mean():.4f}")
        if len(large_increases) > 0:
            print(f"• Average large increase: {large_increases['change'].mean():.4f}")
    
    # Create visualizations
    print("\n🎨 Creating visualizations...")
    create_visualizations(df)
    
    # Print detailed examples
    print(f"\n EXAMPLE CONFIDENCE CHANGES (3 ERRORS):")
    print("=" * 60)
    
    # Show largest decreases and increases
    print("\nLargest confidence DECREASES:")
    largest_decreases = df.nsmallest(5, 'change')
    for _, row in largest_decreases.iterrows():
        correctness = "✓" if row['correct'] else "✗"
        print(f"  {row['id']}: {row['original_confidence']:.2f} → {row['new_confidence']:.2f} "
              f"(Δ{row['change']:+.3f}) {correctness}")
    
    print("\nLargest confidence INCREASES:")
    largest_increases = df.nlargest(5, 'change')
    for _, row in largest_increases.iterrows():
        correctness = "✓" if row['correct'] else "✗"
        print(f"  {row['id']}: {row['original_confidence']:.2f} → {row['new_confidence']:.2f} "
              f"(Δ{row['change']:+.3f}) {correctness}")
    
    return df

def create_visualizations(df):
    """Create comprehensive visualizations for 3 errors only"""
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create a large figure with multiple subplots
    fig = plt.figure(figsize=(20, 16))
    
    # 1. Frequency of confidence change directions
    plt.subplot(3, 3, 1)
    
    # Count samples by change direction
    decreased = len(df[df['change'] < 0])
    unchanged = len(df[df['change'] == 0])
    increased = len(df[df['change'] > 0])
    
    categories = ['Decreased', 'Unchanged', 'Increased']
    counts = [decreased, unchanged, increased]
    colors = ['lightcoral', 'lightgray', 'lightgreen']
    
    bars = plt.bar(categories, counts, alpha=0.8, color=colors)
    plt.xlabel('Confidence Change Direction')
    plt.ylabel('Number of Samples')
    plt.title('Frequency of Confidence Change Directions\n(3 Errors)')
    plt.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                str(count), ha='center', va='bottom', fontweight='bold')
    
    # 2. Confidence change distribution
    plt.subplot(3, 3, 2)
    plt.hist(df['change'], bins=25, alpha=0.7, color='skyblue', density=True, edgecolor='black')
    plt.axvline(x=0, color='red', linestyle='--', alpha=0.7, linewidth=2)
    plt.xlabel('Confidence Change')
    plt.ylabel('Density')
    plt.title('Distribution of Confidence Changes\n(3 Errors)')
    plt.grid(True, alpha=0.3)
    
    # Add statistics text
    mean_change = df['change'].mean()
    std_change = df['change'].std()
    plt.text(0.02, 0.98, f'Mean: {mean_change:.3f}\nStd: {std_change:.3f}', 
             transform=plt.gca().transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 3. Box plot of confidence changes
    plt.subplot(3, 3, 3)
    box_plot = plt.boxplot([df['change']], labels=['3 Errors'], patch_artist=True)
    box_plot['boxes'][0].set_facecolor('lightblue')
    plt.axhline(y=0, color='red', linestyle='--', alpha=0.7)
    plt.ylabel('Confidence Change')
    plt.title('Confidence Change Distribution\n(3 Errors)')
    plt.grid(True, alpha=0.3)
    
    # 4. Confidence changes by correctness
    plt.subplot(3, 3, 4)
    correct_subset = df[df['correct'] == True]
    incorrect_subset = df[df['correct'] == False]
    
    categories = ['Correct', 'Incorrect']
    means = [correct_subset['change'].mean(), incorrect_subset['change'].mean()]
    colors = ['green', 'red']
    
    bars = plt.bar(categories, means, alpha=0.8, color=colors)
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.7)
    plt.xlabel('Answer Correctness')
    plt.ylabel('Average Confidence Change')
    plt.title('Average Confidence Change by Correctness\n(3 Errors)')
    plt.grid(True, alpha=0.3)
    
    # Add value labels
    for bar, mean in zip(bars, means):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005 if mean > 0 else bar.get_height() - 0.01, 
                f'{mean:.3f}', ha='center', va='bottom' if mean > 0 else 'top', fontweight='bold')
    
    # 5. Scatter plot: Original vs New confidence
    plt.subplot(3, 3, 5)
    colors = ['green' if correct else 'red' for correct in df['correct']]
    plt.scatter(df['original_confidence'], df['new_confidence'], c=colors, alpha=0.6, s=50)
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.7, linewidth=2)
    plt.xlabel('Original Confidence')
    plt.ylabel('New Confidence')
    plt.title('Original vs New Confidence\n(3 Errors)')
    plt.legend(['No change line', 'Correct', 'Incorrect'])
    plt.grid(True, alpha=0.3)
    
    # 6. Change magnitude histogram by correctness
    plt.subplot(3, 3, 6)
    correct_changes = df[df['correct'] == True]['change']
    incorrect_changes = df[df['correct'] == False]['change']
    
    plt.hist(correct_changes, bins=20, alpha=0.7, label='Correct', color='green', density=True)
    plt.hist(incorrect_changes, bins=20, alpha=0.7, label='Incorrect', color='red', density=True)
    plt.axvline(x=0, color='black', linestyle='--', alpha=0.7)
    plt.xlabel('Confidence Change')
    plt.ylabel('Density')
    plt.title('Change Distribution by Correctness\n(3 Errors)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 7. Percentage breakdown by correctness
    plt.subplot(3, 3, 7)
    
    # Calculate percentages for correct vs incorrect
    categories = ['Correct', 'Incorrect']
    decreased_pcts = []
    unchanged_pcts = []
    increased_pcts = []
    
    for correct in [True, False]:
        subset = df[df['correct'] == correct]
        total = len(subset)
        decreased_pct = len(subset[subset['change'] < 0]) / total * 100
        unchanged_pct = len(subset[subset['change'] == 0]) / total * 100
        increased_pct = len(subset[subset['change'] > 0]) / total * 100
        
        decreased_pcts.append(decreased_pct)
        unchanged_pcts.append(unchanged_pct)
        increased_pcts.append(increased_pct)
    
    x = np.arange(len(categories))
    width = 0.25
    
    plt.bar(x - width, decreased_pcts, width, label='Decreased', alpha=0.8, color='lightcoral')
    plt.bar(x, unchanged_pcts, width, label='Unchanged', alpha=0.8, color='lightgray')
    plt.bar(x + width, increased_pcts, width, label='Increased', alpha=0.8, color='lightgreen')
    
    plt.xlabel('Answer Correctness')
    plt.ylabel('Percentage of Samples')
    plt.title('Change Direction Breakdown by Correctness\n(3 Errors)')
    plt.xticks(x, categories)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 8. Confidence change ranges
    plt.subplot(3, 3, 8)
    
    # Create bins for confidence changes
    bins = [-1, -0.3, -0.1, 0.1, 0.3, 1]
    labels = ['Large\ndecrease\n(< -0.3)', 'Small\ndecrease\n(-0.3 to -0.1)', 
              'Minimal\nchange\n(-0.1 to 0.1)', 'Small\nincrease\n(0.1 to 0.3)', 
              'Large\nincrease\n(> 0.3)']
    
    counts = []
    for i in range(len(bins)-1):
        count = len(df[(df['change'] >= bins[i]) & (df['change'] < bins[i+1])])
        counts.append(count)
    
    bars = plt.bar(range(len(labels)), counts, alpha=0.8, color='steelblue')
    plt.xlabel('Confidence Change Range')
    plt.ylabel('Number of Samples')
    plt.title('Distribution of Confidence Change Ranges\n(3 Errors)')
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.grid(True, alpha=0.3)
    
    # Add value labels
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                str(count), ha='center', va='bottom', fontweight='bold')
    
    # 9. Summary statistics panel
    plt.subplot(3, 3, 9)
    plt.axis('off')
    
    # Create summary statistics
    stats_text = []
    stats_text.append("SUMMARY STATISTICS (3 ERRORS)")
    stats_text.append("=" * 35)
    
    avg_change = df['change'].mean()
    std_change = df['change'].std()
    min_change = df['change'].min()
    max_change = df['change'].max()
    
    decreased = len(df[df['change'] < 0])
    unchanged = len(df[df['change'] == 0])
    increased = len(df[df['change'] > 0])
    
    stats_text.append(f"\nTOTAL SAMPLES: {len(df)}")
    stats_text.append(f"Mean: {avg_change:.4f}")
    stats_text.append(f"Std:  {std_change:.4f}")
    stats_text.append(f"Min:  {min_change:.3f}")
    stats_text.append(f"Max:  {max_change:.3f}")
    stats_text.append(f"")
    stats_text.append(f"DIRECTION BREAKDOWN:")
    stats_text.append(f"↓ Decreased: {decreased} ({decreased/len(df)*100:.1f}%)")
    stats_text.append(f"= Unchanged: {unchanged} ({unchanged/len(df)*100:.1f}%)")
    stats_text.append(f"↑ Increased: {increased} ({increased/len(df)*100:.1f}%)")
    
    # Add average change for those that changed
    changed_samples = df[df['change'] != 0]
    if len(changed_samples) > 0:
        avg_change_for_changed = changed_samples['change'].mean()
        stats_text.append(f"")
        stats_text.append(f"CHANGED SAMPLES: {len(changed_samples)}")
        stats_text.append(f"Avg Δ (changed): {avg_change_for_changed:.4f}")
        
        # Breakdown by correctness
        correct_changed = changed_samples[changed_samples['correct'] == True]
        incorrect_changed = changed_samples[changed_samples['correct'] == False]
        
        if len(correct_changed) > 0:
            stats_text.append(f"Correct avg Δ: {correct_changed['change'].mean():.4f}")
        if len(incorrect_changed) > 0:
            stats_text.append(f"Incorrect avg Δ: {incorrect_changed['change'].mean():.4f}")
    
    plt.text(0.05, 0.95, '\n'.join(stats_text), transform=plt.gca().transAxes, 
             fontsize=9, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    
    # Save the visualization
    output_path = 'figures/confidence_analysis_3_errors_only.png'
    os.makedirs('figures', exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Visualization saved as '{output_path}'")

if __name__ == "__main__":
    # Ensure we're in the right directory
    if not os.path.exists('data/structured_results.jsonl'):
        print(f"Error: Please run this script from the confidinterp directory")
        exit(1)
    
    df = analyze_confidence_changes()
    
    print(f"\n Analysis complete! Processed {len(df)} samples with 3 errors.")
    print(f"Check the generated visualization for detailed insights.")