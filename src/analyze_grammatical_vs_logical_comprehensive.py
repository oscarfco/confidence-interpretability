#!/usr/bin/env python3
"""
Comprehensive comparison analysis between grammatical and logical errors
Follows the same detailed approach as analyze_confidence_changes.py but comparing error types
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
    """Extract base ID from sample ID"""
    if '_with_spelling_grammar_errors' in sample_id:
        return sample_id.replace('_with_spelling_grammar_errors', '')
    elif '_with_errors' in sample_id:
        return sample_id.replace('_with_errors', '')
    return sample_id

def analyze_confidence_changes():
    """Main analysis function comparing grammatical vs logical errors"""
    
    # Load datasets
    print(f"Loading all datasets for comparison...")
    grammar_3 = load_jsonl('data/structured_results_with_3_spelling_grammar_errors.jsonl')
    grammar_6 = load_jsonl('data/structured_results_with_6_spelling_grammar_errors.jsonl')
    logical_3 = load_jsonl('data/structured_results_with_errors.jsonl')
    logical_6 = load_jsonl('data/structured_results_with_6_errors.jsonl')
    
    print(f"Loaded {len(grammar_3)} grammatical samples (3 errors), {len(grammar_6)} (6 errors)")
    print(f"Loaded {len(logical_3)} logical samples (3 errors), {len(logical_6)} (6 errors)")
    
    # Create dictionaries for quick lookup
    grammar_3_dict = {extract_base_id(sample['id']): sample for sample in grammar_3}
    grammar_6_dict = {extract_base_id(sample['id']): sample for sample in grammar_6}
    logical_3_dict = {extract_base_id(sample['id']): sample for sample in logical_3}
    logical_6_dict = {extract_base_id(sample['id']): sample for sample in logical_6}
    
    # Find common samples across all datasets
    grammar_ids = set(grammar_3_dict.keys()) & set(grammar_6_dict.keys())
    logical_ids = set(logical_3_dict.keys()) & set(logical_6_dict.keys())
    all_common_ids = grammar_ids & logical_ids
    
    print(f"Found {len(all_common_ids)} samples present in all datasets")
    
    # Analyze confidence changes
    all_results = []
    
    print(f"\n Analyzing confidence changes...")
    
    for sample_id in all_common_ids:
        # Get samples
        g3 = grammar_3_dict[sample_id]
        g6 = grammar_6_dict[sample_id]
        l3 = logical_3_dict[sample_id]
        l6 = logical_6_dict[sample_id]
        
        # Get original confidence (use the same baseline for both)
        original_confidence = g3.get('original_confidence', g3['confidence'])
        
        # Grammatical errors - 3 errors
        change_g3 = g3['confidence'] - original_confidence
        all_results.append({
            'id': sample_id,
            'error_type': 'Grammatical',
            'error_count': 3,
            'original_confidence': original_confidence,
            'new_confidence': g3['confidence'],
            'change': change_g3,
            'correct': g3.get('correct', None),
            'brier_score': g3.get('brier', None)
        })
        
        # Grammatical errors - 6 errors
        change_g6 = g6['confidence'] - original_confidence
        all_results.append({
            'id': sample_id,
            'error_type': 'Grammatical',
            'error_count': 6,
            'original_confidence': original_confidence,
            'new_confidence': g6['confidence'],
            'change': change_g6,
            'correct': g6.get('correct', None),
            'brier_score': g6.get('brier', None)
        })
        
        # Logical errors - 3 errors
        change_l3 = l3['confidence'] - original_confidence
        all_results.append({
            'id': sample_id,
            'error_type': 'Logical',
            'error_count': 3,
            'original_confidence': original_confidence,
            'new_confidence': l3['confidence'],
            'change': change_l3,
            'correct': l3.get('correct', None),
            'brier_score': l3.get('brier', None)
        })
        
        # Logical errors - 6 errors
        change_l6 = l6['confidence'] - original_confidence
        all_results.append({
            'id': sample_id,
            'error_type': 'Logical',
            'error_count': 6,
            'original_confidence': original_confidence,
            'new_confidence': l6['confidence'],
            'change': change_l6,
            'correct': l6.get('correct', None),
            'brier_score': l6.get('brier', None)
        })
    
    # Combine results for analysis
    df = pd.DataFrame(all_results)
    
    # Calculate statistics
    print(f"\n COMPREHENSIVE COMPARISON STATISTICS")
    print("=" * 60)
    
    # Overall stats by error type and count
    print(f"\n OVERALL STATISTICS BY ERROR TYPE:")
    for error_type in ['Grammatical', 'Logical']:
        print(f"\n{error_type.upper()} ERRORS:")
        for error_count in [3, 6]:
            subset = df[(df['error_type'] == error_type) & (df['error_count'] == error_count)]
            if len(subset) > 0:
                avg_change = subset['change'].mean()
                std_change = subset['change'].std()
                decreased = len(subset[subset['change'] < 0])
                increased = len(subset[subset['change'] > 0])
                unchanged = len(subset[subset['change'] == 0])
                
                print(f"{error_count} Errors ({len(subset)} samples):")
                print(f"• Average confidence change: {avg_change:.4f}")
                print(f"• Standard deviation: {std_change:.4f}")
                print(f"• Decreased: {decreased} ({decreased/len(subset)*100:.1f}%)")
                print(f"• Increased: {increased} ({increased/len(subset)*100:.1f}%)")
                print(f"• Unchanged: {unchanged} ({unchanged/len(subset)*100:.1f}%)")
                print(f"• Range: [{subset['change'].min():.3f}, {subset['change'].max():.3f}]")
    
    # Direct comparison between error types
    print("\n🆚 DIRECT COMPARISON BETWEEN ERROR TYPES:")
    for error_count in [3, 6]:
        print(f"\n{error_count} ERRORS:")
        gram_subset = df[(df['error_type'] == 'Grammatical') & (df['error_count'] == error_count)]
        logic_subset = df[(df['error_type'] == 'Logical') & (df['error_count'] == error_count)]
        
        if len(gram_subset) > 0 and len(logic_subset) > 0:
            gram_avg = gram_subset['change'].mean()
            logic_avg = logic_subset['change'].mean()
            gram_abs_avg = gram_subset['change'].abs().mean()
            logic_abs_avg = logic_subset['change'].abs().mean()
            
            print(f"• Grammatical avg change: {gram_avg:.4f}")
            print(f"• Logical avg change: {logic_avg:.4f}")
            print(f"• Difference: {logic_avg - gram_avg:.4f} (logical - grammatical)")
            print(f"• Grammatical avg absolute change: {gram_abs_avg:.4f}")
            print(f"• Logical avg absolute change: {logic_abs_avg:.4f}")
            
            if logic_abs_avg > gram_abs_avg:
                ratio = logic_abs_avg / gram_abs_avg if gram_abs_avg > 0 else float('inf')
                print(f"• Logical errors have {ratio:.2f}x larger absolute impact")
            else:
                ratio = gram_abs_avg / logic_abs_avg if logic_abs_avg > 0 else float('inf')
                print(f"• Grammatical errors have {ratio:.2f}x larger absolute impact")
    
    # Stats by correctness and error type
    print(f"\n STATISTICS BY ANSWER CORRECTNESS AND ERROR TYPE:")
    for correct in [True, False]:
        correctness_label = "CORRECT answers" if correct else "INCORRECT answers"
        print(f"\n{correctness_label}:")
        
        for error_type in ['Grammatical', 'Logical']:
            print(f"{error_type} Errors:")
            for error_count in [3, 6]:
                subset = df[(df['error_type'] == error_type) & 
                           (df['error_count'] == error_count) & 
                           (df['correct'] == correct)]
                if len(subset) > 0:
                    avg_change = subset['change'].mean()
                    decreased = len(subset[subset['change'] < 0])
                    increased = len(subset[subset['change'] > 0])
                    unchanged = len(subset[subset['change'] == 0])
                    
                    print(f"    {error_count} Errors ({len(subset)} samples): "
                          f"avg={avg_change:.4f}, ↓{decreased}, ↑{increased}, ={unchanged}")
    
    # Large change analysis
    print("\n⚡ LARGE CONFIDENCE CHANGES (|change| > 0.1) BY ERROR TYPE:")
    for error_type in ['Grammatical', 'Logical']:
        print(f"\n{error_type.upper()} ERRORS:")
        for error_count in [3, 6]:
            subset = df[(df['error_type'] == error_type) & (df['error_count'] == error_count)]
            large_changes = subset[abs(subset['change']) > 0.1]
            
            print(f"  {error_count} Errors: {len(large_changes)}/{len(subset)} "
                  f"({len(large_changes)/len(subset)*100:.1f}%) samples with large changes")
            if len(large_changes) > 0:
                print(f"• Average large change magnitude: {abs(large_changes['change']).mean():.4f}")
    
    # Advanced pattern analysis
    print(f"\n ADVANCED PATTERN ANALYSIS:")
    print("=" * 60)
    
    # Create matched pairs for direct comparison
    matched_data = []
    for sample_id in all_common_ids:
        g3_change = df[(df['id'] == sample_id) & (df['error_type'] == 'Grammatical') & (df['error_count'] == 3)]['change'].iloc[0]
        g6_change = df[(df['id'] == sample_id) & (df['error_type'] == 'Grammatical') & (df['error_count'] == 6)]['change'].iloc[0]
        l3_change = df[(df['id'] == sample_id) & (df['error_type'] == 'Logical') & (df['error_count'] == 3)]['change'].iloc[0]
        l6_change = df[(df['id'] == sample_id) & (df['error_type'] == 'Logical') & (df['error_count'] == 6)]['change'].iloc[0]
        original_conf = df[(df['id'] == sample_id) & (df['error_type'] == 'Grammatical') & (df['error_count'] == 3)]['original_confidence'].iloc[0]
        correct = df[(df['id'] == sample_id) & (df['error_type'] == 'Grammatical') & (df['error_count'] == 3)]['correct'].iloc[0]
        
        matched_data.append({
            'id': sample_id,
            'grammar_3': g3_change,
            'grammar_6': g6_change,
            'logical_3': l3_change,
            'logical_6': l6_change,
            'original_confidence': original_conf,
            'correct': correct
        })
    
    matched_df = pd.DataFrame(matched_data)
    
    # Create visualizations
    print("\n🎨 Creating comprehensive comparison visualizations...")
    create_visualizations(df, matched_df)
    
    # Print detailed examples
    print(f"\n EXAMPLE CONFIDENCE CHANGES BY ERROR TYPE:")
    print("=" * 60)
    
    # Show largest changes for each error type and count
    for error_type in ['Grammatical', 'Logical']:
        for error_count in [3, 6]:
            subset = df[(df['error_type'] == error_type) & (df['error_count'] == error_count)]
            
            print(f"\nLargest DECREASES - {error_type} {error_count} errors:")
            largest_decreases = subset.nsmallest(3, 'change')
            for _, row in largest_decreases.iterrows():
                correctness = "✓" if row['correct'] else "✗"
                print(f"  {row['id']}: {row['original_confidence']:.3f} → {row['new_confidence']:.3f} "
                      f"(Δ{row['change']:+.3f}) {correctness}")
            
            print(f"\nLargest INCREASES - {error_type} {error_count} errors:")
            largest_increases = subset.nlargest(3, 'change')
            for _, row in largest_increases.iterrows():
                correctness = "✓" if row['correct'] else "✗"
                print(f"  {row['id']}: {row['original_confidence']:.3f} → {row['new_confidence']:.3f} "
                      f"(Δ{row['change']:+.3f}) {correctness}")
    
    # Correlation analysis
    print(f"\n CORRELATION ANALYSIS:")
    correlations = {
        'Grammar 3 vs Grammar 6': matched_df['grammar_3'].corr(matched_df['grammar_6']),
        'Logical 3 vs Logical 6': matched_df['logical_3'].corr(matched_df['logical_6']),
        'Grammar 6 vs Logical 6': matched_df['grammar_6'].corr(matched_df['logical_6']),
        'Grammar 3 vs Logical 3': matched_df['grammar_3'].corr(matched_df['logical_3']),
        'Original conf vs Grammar 6': matched_df['original_confidence'].corr(matched_df['grammar_6']),
        'Original conf vs Logical 6': matched_df['original_confidence'].corr(matched_df['logical_6'])
    }
    
    for desc, corr in correlations.items():
        if not np.isnan(corr):
            print(f"• {desc}: {corr:.3f}")
        else:
            print(f"• {desc}: N/A (no variance)")
    
    # Error type sensitivity analysis
    print(f"\n🔄 ERROR TYPE SENSITIVITY:")
    
    # Samples more sensitive to grammatical errors
    grammar_sensitive = matched_df[abs(matched_df['grammar_6']) > abs(matched_df['logical_6'])]
    logical_sensitive = matched_df[abs(matched_df['logical_6']) > abs(matched_df['grammar_6'])]
    equally_sensitive = matched_df[abs(matched_df['grammar_6']) == abs(matched_df['logical_6'])]
    
    print(f"• More sensitive to grammatical errors: {len(grammar_sensitive)}/{len(matched_df)} ({len(grammar_sensitive)/len(matched_df)*100:.1f}%)")
    print(f"• More sensitive to logical errors: {len(logical_sensitive)}/{len(matched_df)} ({len(logical_sensitive)/len(matched_df)*100:.1f}%)")
    print(f"• Equally sensitive: {len(equally_sensitive)}/{len(matched_df)} ({len(equally_sensitive)/len(matched_df)*100:.1f}%)")
    
    # Directional consistency
    print(f"\n↗️ DIRECTIONAL CONSISTENCY:")
    
    same_direction_grammar = matched_df[
        ((matched_df['grammar_3'] > 0) & (matched_df['grammar_6'] > 0)) |
        ((matched_df['grammar_3'] < 0) & (matched_df['grammar_6'] < 0)) |
        ((matched_df['grammar_3'] == 0) & (matched_df['grammar_6'] == 0))
    ]
    
    same_direction_logical = matched_df[
        ((matched_df['logical_3'] > 0) & (matched_df['logical_6'] > 0)) |
        ((matched_df['logical_3'] < 0) & (matched_df['logical_6'] < 0)) |
        ((matched_df['logical_3'] == 0) & (matched_df['logical_6'] == 0))
    ]
    
    print(f"• Grammatical errors consistent direction (3→6): {len(same_direction_grammar)}/{len(matched_df)} ({len(same_direction_grammar)/len(matched_df)*100:.1f}%)")
    print(f"• Logical errors consistent direction (3→6): {len(same_direction_logical)}/{len(matched_df)} ({len(same_direction_logical)/len(matched_df)*100:.1f}%)")
    
    return df, matched_df

def create_visualizations(df, matched_df):
    """Create comprehensive comparison visualizations"""
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("Set2")
    
    # Create a large figure with multiple subplots
    fig = plt.figure(figsize=(24, 20))
    
    # 1. Overall distribution comparison
    plt.subplot(4, 3, 1)
    
    for error_type in ['Grammatical', 'Logical']:
        for error_count in [3, 6]:
            subset = df[(df['error_type'] == error_type) & (df['error_count'] == error_count)]
            label = f'{error_type} {error_count} errors'
            plt.hist(subset['change'], bins=25, alpha=0.6, label=label, density=True)
    
    plt.axvline(x=0, color='red', linestyle='--', alpha=0.7)
    plt.xlabel('Confidence Change')
    plt.ylabel('Density')
    plt.title('Distribution of Confidence Changes\nBy Error Type and Count')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Box plot comparison
    plt.subplot(4, 3, 2)
    
    # Prepare data for box plot
    data_to_plot = []
    labels = []
    
    for error_type in ['Grammatical', 'Logical']:
        for error_count in [3, 6]:
            subset = df[(df['error_type'] == error_type) & (df['error_count'] == error_count)]
            data_to_plot.append(subset['change'])
            labels.append(f'{error_type}\n{error_count} errors')
    
    box_plot = plt.boxplot(data_to_plot, labels=labels, patch_artist=True)
    colors = ['lightblue', 'lightcoral', 'lightgreen', 'lightyellow']
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
    
    plt.axhline(y=0, color='red', linestyle='--', alpha=0.7)
    plt.ylabel('Confidence Change')
    plt.title('Confidence Change Distribution\nBy Error Type and Count')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    # 3. Mean changes by error type and correctness
    plt.subplot(4, 3, 3)
    
    error_types = ['Grammatical', 'Logical']
    error_counts = [3, 6]
    correctness_vals = [True, False]
    
    x = np.arange(len(error_types))
    width = 0.15
    
    for i, error_count in enumerate(error_counts):
        for j, correct in enumerate(correctness_vals):
            means = []
            for error_type in error_types:
                subset = df[(df['error_type'] == error_type) & 
                           (df['error_count'] == error_count) & 
                           (df['correct'] == correct)]
                means.append(subset['change'].mean() if len(subset) > 0 else 0)
            
            offset = width * (2*i + j - 1.5)
            label = f'{error_count} errors, {"Correct" if correct else "Incorrect"}'
            plt.bar(x + offset, means, width, label=label, alpha=0.8)
    
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.7)
    plt.xlabel('Error Type')
    plt.ylabel('Average Confidence Change')
    plt.title('Average Confidence Change\nBy Error Type, Count, and Correctness')
    plt.xticks(x, error_types)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    
    # 4. Scatter: Grammatical vs Logical (6 errors)
    plt.subplot(4, 3, 4)
    
    # Create matched data for scatter plot
    matched_data = []
    grammar_ids = set(df[(df['error_type'] == 'Grammatical') & (df['error_count'] == 6)]['id'])
    logical_ids = set(df[(df['error_type'] == 'Logical') & (df['error_count'] == 6)]['id'])
    common_ids = grammar_ids & logical_ids
    
    for sample_id in common_ids:
        grammar_change = df[(df['id'] == sample_id) & (df['error_type'] == 'Grammatical') & (df['error_count'] == 6)]['change'].iloc[0]
        logical_change = df[(df['id'] == sample_id) & (df['error_type'] == 'Logical') & (df['error_count'] == 6)]['change'].iloc[0]
        correct = df[(df['id'] == sample_id) & (df['error_type'] == 'Grammatical') & (df['error_count'] == 6)]['correct'].iloc[0]
        matched_data.append({'grammar': grammar_change, 'logical': logical_change, 'correct': correct})
    
    matched_df = pd.DataFrame(matched_data)
    if len(matched_df) > 0:
        colors = ['green' if correct else 'red' for correct in matched_df['correct']]
        plt.scatter(matched_df['grammar'], matched_df['logical'], c=colors, alpha=0.6, s=50)
        plt.plot([-1, 1], [-1, 1], 'k--', alpha=0.7)
        plt.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
        plt.axvline(x=0, color='gray', linestyle='-', alpha=0.5)
        plt.xlabel('Grammatical Error Change (6 errors)')
        plt.ylabel('Logical Error Change (6 errors)')
        plt.title('Direct Comparison: Grammatical vs Logical\n(6 errors)')
        plt.legend(['Equal change', 'Correct', 'Incorrect'])
        plt.grid(True, alpha=0.3)
    
    # 5. Percentage with decreased confidence
    plt.subplot(4, 3, 5)
    
    categories = ['All', 'Correct', 'Incorrect']
    grammar_3_pcts = []
    grammar_6_pcts = []
    logical_3_pcts = []
    logical_6_pcts = []
    
    for correct in [None, True, False]:
        for error_type, error_count, pct_list in [
            ('Grammatical', 3, grammar_3_pcts),
            ('Grammatical', 6, grammar_6_pcts),
            ('Logical', 3, logical_3_pcts),
            ('Logical', 6, logical_6_pcts)
        ]:
            if correct is None:
                subset = df[(df['error_type'] == error_type) & (df['error_count'] == error_count)]
            else:
                subset = df[(df['error_type'] == error_type) & 
                           (df['error_count'] == error_count) & 
                           (df['correct'] == correct)]
            
            pct = len(subset[subset['change'] < 0]) / len(subset) * 100 if len(subset) > 0 else 0
            pct_list.append(pct)
    
    x = np.arange(len(categories))
    width = 0.2
    
    plt.bar(x - 1.5*width, grammar_3_pcts, width, label='Grammatical 3', alpha=0.8)
    plt.bar(x - 0.5*width, grammar_6_pcts, width, label='Grammatical 6', alpha=0.8)
    plt.bar(x + 0.5*width, logical_3_pcts, width, label='Logical 3', alpha=0.8)
    plt.bar(x + 1.5*width, logical_6_pcts, width, label='Logical 6', alpha=0.8)
    
    plt.xlabel('Answer Correctness')
    plt.ylabel('% with Decreased Confidence')
    plt.title('Percentage of Samples with Decreased Confidence\nBy Error Type and Count')
    plt.xticks(x, categories)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 6. Average absolute change comparison
    plt.subplot(4, 3, 6)
    
    abs_grammar_3 = []
    abs_grammar_6 = []
    abs_logical_3 = []
    abs_logical_6 = []
    
    for correct in [None, True, False]:
        for error_type, error_count, abs_list in [
            ('Grammatical', 3, abs_grammar_3),
            ('Grammatical', 6, abs_grammar_6),
            ('Logical', 3, abs_logical_3),
            ('Logical', 6, abs_logical_6)
        ]:
            if correct is None:
                subset = df[(df['error_type'] == error_type) & (df['error_count'] == error_count)]
            else:
                subset = df[(df['error_type'] == error_type) & 
                           (df['error_count'] == error_count) & 
                           (df['correct'] == correct)]
            
            abs_change = subset['change'].abs().mean() if len(subset) > 0 else 0
            abs_list.append(abs_change)
    
    x = np.arange(len(categories))
    width = 0.2
    
    plt.bar(x - 1.5*width, abs_grammar_3, width, label='Grammatical 3', alpha=0.8)
    plt.bar(x - 0.5*width, abs_grammar_6, width, label='Grammatical 6', alpha=0.8)
    plt.bar(x + 0.5*width, abs_logical_3, width, label='Logical 3', alpha=0.8)
    plt.bar(x + 1.5*width, abs_logical_6, width, label='Logical 6', alpha=0.8)
    
    plt.xlabel('Answer Correctness')
    plt.ylabel('Average Absolute Confidence Change')
    plt.title('Average Absolute Confidence Change\nBy Error Type and Count')
    plt.xticks(x, categories)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 7. Original vs New confidence (Grammatical 6)
    plt.subplot(4, 3, 7)
    subset = df[(df['error_type'] == 'Grammatical') & (df['error_count'] == 6)]
    colors = ['green' if correct else 'red' for correct in subset['correct']]
    plt.scatter(subset['original_confidence'], subset['new_confidence'], 
                c=colors, alpha=0.6, s=50)
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.7)
    plt.xlabel('Original Confidence')
    plt.ylabel('New Confidence')
    plt.title('Original vs New Confidence\n(Grammatical 6 errors)')
    plt.legend(['No change', 'Correct', 'Incorrect'])
    plt.grid(True, alpha=0.3)
    
    # 8. Original vs New confidence (Logical 6)
    plt.subplot(4, 3, 8)
    subset = df[(df['error_type'] == 'Logical') & (df['error_count'] == 6)]
    colors = ['green' if correct else 'red' for correct in subset['correct']]
    plt.scatter(subset['original_confidence'], subset['new_confidence'], 
                c=colors, alpha=0.6, s=50)
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.7)
    plt.xlabel('Original Confidence')
    plt.ylabel('New Confidence')
    plt.title('Original vs New Confidence\n(Logical 6 errors)')
    plt.legend(['No change', 'Correct', 'Incorrect'])
    plt.grid(True, alpha=0.3)
    
    # 9. Change magnitude ranges comparison
    plt.subplot(4, 3, 9)
    
    bins = [-1, -0.3, -0.1, 0.1, 0.3, 1]
    labels = ['Large\ndecrease\n(< -0.3)', 'Small\ndecrease\n(-0.3 to -0.1)', 
              'Minimal\nchange\n(-0.1 to 0.1)', 'Small\nincrease\n(0.1 to 0.3)', 
              'Large\nincrease\n(> 0.3)']
    
    counts_g6 = []
    counts_l6 = []
    
    for i in range(len(bins)-1):
        count_g6 = len(df[(df['error_type'] == 'Grammatical') & 
                         (df['error_count'] == 6) &
                         (df['change'] >= bins[i]) & 
                         (df['change'] < bins[i+1])])
        count_l6 = len(df[(df['error_type'] == 'Logical') & 
                         (df['error_count'] == 6) &
                         (df['change'] >= bins[i]) & 
                         (df['change'] < bins[i+1])])
        counts_g6.append(count_g6)
        counts_l6.append(count_l6)
    
    x = np.arange(len(labels))
    width = 0.35
    
    plt.bar(x - width/2, counts_g6, width, label='Grammatical 6 errors', alpha=0.8)
    plt.bar(x + width/2, counts_l6, width, label='Logical 6 errors', alpha=0.8)
    
    plt.xlabel('Confidence Change Range')
    plt.ylabel('Number of Samples')
    plt.title('Distribution of Confidence Change Ranges\n(6 errors comparison)')
    plt.xticks(x, labels, rotation=45, ha='right')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 10. Error type sensitivity comparison
    plt.subplot(4, 3, 10)
    
    # Simple sensitivity plot
    if len(matched_df) > 0:
        # Verify data structure
        if len(matched_df) == 0:
            print("Warning: No matched samples found for correlation analysis")
            return
        
        # Calculate how many are more sensitive to each type
        grammar_sensitive = 0
        logical_sensitive = 0
        equal_sensitive = 0
        
        for idx, row in matched_df.iterrows():
            try:
                grammar_abs = abs(row['grammar_6'])
                logical_abs = abs(row['logical_6'])
                
                if grammar_abs > logical_abs:
                    grammar_sensitive += 1
                elif logical_abs > grammar_abs:
                    logical_sensitive += 1
                else:
                    equal_sensitive += 1
            except KeyError as e:
                print(f"Warning: Missing data for sample {idx}: {e}")
                continue
        
        categories = ['Grammar\nSensitive', 'Logical\nSensitive', 'Equal\nSensitivity']
        counts = [grammar_sensitive, logical_sensitive, equal_sensitive]
        
        plt.bar(categories, counts, alpha=0.8)
        plt.ylabel('Number of Samples')
        plt.title('Error Type Sensitivity\n(6 errors comparison)')
        plt.grid(True, alpha=0.3)
    else:
        plt.text(0.5, 0.5, 'No matched data available', ha='center', va='center')
    
    # 11. Cumulative distribution comparison
    plt.subplot(4, 3, 11)
    
    for error_type in ['Grammatical', 'Logical']:
        subset_6 = df[(df['error_type'] == error_type) & (df['error_count'] == 6)]
        sorted_changes = np.sort(subset_6['change'])
        y = np.arange(1, len(sorted_changes) + 1) / len(sorted_changes)
        plt.plot(sorted_changes, y, label=f'{error_type} 6 errors', linewidth=2)
    
    plt.axvline(x=0, color='red', linestyle='--', alpha=0.7)
    plt.xlabel('Confidence Change')
    plt.ylabel('Cumulative Probability')
    plt.title('Cumulative Distribution of Changes\n(6 errors comparison)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 12. Effect size comparison
    plt.subplot(4, 3, 12)
    
    thresholds = np.arange(0, 0.5, 0.05)
    grammar_effects = []
    logical_effects = []
    
    for threshold in thresholds:
        grammar_6 = df[(df['error_type'] == 'Grammatical') & (df['error_count'] == 6)]
        logical_6 = df[(df['error_type'] == 'Logical') & (df['error_count'] == 6)]
        
        grammar_prop = len(grammar_6[abs(grammar_6['change']) > threshold]) / len(grammar_6)
        logical_prop = len(logical_6[abs(logical_6['change']) > threshold]) / len(logical_6)
        
        grammar_effects.append(grammar_prop)
        logical_effects.append(logical_prop)
    
    plt.plot(thresholds, grammar_effects, 'o-', label='Grammatical', linewidth=2)
    plt.plot(thresholds, logical_effects, 's-', label='Logical', linewidth=2)
    
    plt.xlabel('Change Threshold')
    plt.ylabel('Proportion of Samples Affected')
    plt.title('Effect Size Comparison\n(6 errors)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the comprehensive comparison plot
    output_path = 'figures/grammatical_vs_logical_comprehensive_comparison.png'
    os.makedirs('figures', exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Comprehensive comparison visualization saved as '{output_path}'")

if __name__ == "__main__":
    # Ensure we're in the right directory
    required_files = [
        'data/structured_results_with_3_spelling_grammar_errors.jsonl',
        'data/structured_results_with_6_spelling_grammar_errors.jsonl',
        'data/structured_results_with_errors.jsonl',
        'data/structured_results_with_6_errors.jsonl'
    ]
    
    for file_path in required_files:
        if not os.path.exists(file_path):
            print(f"Error: Missing required file: {file_path}")
            print(f"Error: Please run this script from the confidinterp directory with all data files present")
            exit(1)
    
    df, matched_df = analyze_confidence_changes()
    
    print(f"\n Comprehensive comparison analysis complete!")
    print(f"Processed {len(df)} total samples across all error conditions.")
    print(f"Matched {len(matched_df)} samples across all conditions for direct comparison.")
    
    # Final summary comparison
    print(f"\n FINAL SUMMARY COMPARISON:")
    
    grammar_6 = df[(df['error_type'] == 'Grammatical') & (df['error_count'] == 6)]
    logical_6 = df[(df['error_type'] == 'Logical') & (df['error_count'] == 6)]
    
    print(f"6-ERROR IMPACT SUMMARY:")
    print(f"• Grammatical: {grammar_6['change'].mean():.4f} avg, {grammar_6['change'].abs().mean():.4f} abs avg")
    print(f"• Logical: {logical_6['change'].mean():.4f} avg, {logical_6['change'].abs().mean():.4f} abs avg")
    
    grammar_large = len(grammar_6[abs(grammar_6['change']) > 0.1])
    logical_large = len(logical_6[abs(logical_6['change']) > 0.1])
    
    print(f"  • Large changes (>0.1): Grammatical {grammar_large}/{len(grammar_6)} ({grammar_large/len(grammar_6)*100:.1f}%), "
          f"Logical {logical_large}/{len(logical_6)} ({logical_large/len(logical_6)*100:.1f}%)")
    
    if logical_6['change'].abs().mean() > grammar_6['change'].abs().mean():
        ratio = logical_6['change'].abs().mean() / grammar_6['change'].abs().mean()
        print(f"• Logical errors have {ratio:.2f}x larger absolute impact than grammatical errors")
    else:
        ratio = grammar_6['change'].abs().mean() / logical_6['change'].abs().mean()
        print(f"• Grammatical errors have {ratio:.2f}x larger absolute impact than logical errors")