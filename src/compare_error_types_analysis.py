#!/usr/bin/env python3
"""
Comparative analysis between spelling/grammar errors and logical errors
Shows how different types of errors affect model confidence differently.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path

def load_jsonl(file_path):
    """Load JSONL file into a list of dictionaries"""
    samples = []
    with open(file_path, 'r') as f:
        for line in f:
            samples.append(json.loads(line))
    return samples

def extract_base_id(sample_id):
    """Extract base ID from sample ID"""
    return sample_id.replace('_with_spelling_grammar_errors', '').replace('_with_errors', '')

def create_comparison_analysis():
    """Create comparative analysis between error types"""
    
    print(f"COMPARATIVE ERROR TYPE ANALYSIS")
    print("=" * 80)
    
    # Load all datasets
    print(f"\n Loading datasets...")
    try:
        spell_3 = load_jsonl('data/structured_results_with_3_spelling_grammar_errors.jsonl')
        spell_6 = load_jsonl('data/structured_results_with_6_spelling_grammar_errors.jsonl')
        logic_3 = load_jsonl('data/structured_results_with_errors.jsonl')
        logic_6 = load_jsonl('data/structured_results_with_6_errors.jsonl')
        
        print(f"Loaded spelling/grammar: {len(spell_3)} (3 errors), {len(spell_6)} (6 errors)")
        print(f"Loaded logical errors: {len(logic_3)} (3 errors), {len(logic_6)} (6 errors)")
    except FileNotFoundError as e:
        print(f"Error: Error loading files: {e}")
        return
    
    # Create comparison data
    comparison_data = []
    
    # Process spelling/grammar errors
    spell_3_dict = {extract_base_id(sample['id']): sample for sample in spell_3}
    spell_6_dict = {extract_base_id(sample['id']): sample for sample in spell_6}
    
    for sample_id in set(spell_3_dict.keys()) & set(spell_6_dict.keys()):
        s3 = spell_3_dict[sample_id]
        s6 = spell_6_dict[sample_id]
        
        original_conf = s3.get('original_confidence', s3['confidence'])
        
        comparison_data.append({
            'id': sample_id,
            'error_type': 'Spelling/Grammar',
            'original_confidence': original_conf,
            'change_3_errors': s3['confidence'] - original_conf,
            'change_6_errors': s6['confidence'] - original_conf,
            'confidence_3': s3['confidence'],
            'confidence_6': s6['confidence'],
            'correct': s3.get('correct', None)
        })
    
    # Process logical errors
    logic_3_dict = {extract_base_id(sample['id']): sample for sample in logic_3}
    logic_6_dict = {extract_base_id(sample['id']): sample for sample in logic_6}
    
    for sample_id in set(logic_3_dict.keys()) & set(logic_6_dict.keys()):
        l3 = logic_3_dict[sample_id]
        l6 = logic_6_dict[sample_id]
        
        original_conf = l3.get('original_confidence', l3['confidence'])
        
        comparison_data.append({
            'id': sample_id,
            'error_type': 'Logical',
            'original_confidence': original_conf,
            'change_3_errors': l3['confidence'] - original_conf,
            'change_6_errors': l6['confidence'] - original_conf,
            'confidence_3': l3['confidence'],
            'confidence_6': l6['confidence'],
            'correct': l3.get('correct', None)
        })
    
    df = pd.DataFrame(comparison_data)
    
    # Print comparative statistics
    print_comparative_statistics(df)
    
    # Create comparative visualizations
    create_comparative_visualizations(df)
    
    return df

def print_comparative_statistics(df):
    """Print comparative statistical analysis"""
    
    print(f"\n COMPARATIVE STATISTICAL ANALYSIS")
    print("=" * 80)
    
    # Group by error type
    print(f"\n MEAN CONFIDENCE CHANGES BY ERROR TYPE:")
    
    for error_type in ['Spelling/Grammar', 'Logical']:
        subset = df[df['error_type'] == error_type]
        print(f"\n{error_type} Errors ({len(subset)} samples):")
        print(f"• Mean change (3 errors): {subset['change_3_errors'].mean():.4f}")
        print(f"• Mean change (6 errors): {subset['change_6_errors'].mean():.4f}")
        print(f"• Std dev (3 errors): {subset['change_3_errors'].std():.4f}")
        print(f"• Std dev (6 errors): {subset['change_6_errors'].std():.4f}")
    
    # Distribution comparison
    print(f"\n DISTRIBUTION COMPARISON:")
    
    for error_type in ['Spelling/Grammar', 'Logical']:
        subset = df[df['error_type'] == error_type]
        
        print(f"\n{error_type} - 3 errors:")
        decreased_3 = len(subset[subset['change_3_errors'] < 0])
        increased_3 = len(subset[subset['change_3_errors'] > 0])
        unchanged_3 = len(subset[subset['change_3_errors'] == 0])
        print(f"• Decreased: {decreased_3}/{len(subset)} ({decreased_3/len(subset)*100:.1f}%)")
        print(f"• Increased: {increased_3}/{len(subset)} ({increased_3/len(subset)*100:.1f}%)")
        print(f"• Unchanged: {unchanged_3}/{len(subset)} ({unchanged_3/len(subset)*100:.1f}%)")
        
        print(f"\n{error_type} - 6 errors:")
        decreased_6 = len(subset[subset['change_6_errors'] < 0])
        increased_6 = len(subset[subset['change_6_errors'] > 0])
        unchanged_6 = len(subset[subset['change_6_errors'] == 0])
        print(f"• Decreased: {decreased_6}/{len(subset)} ({decreased_6/len(subset)*100:.1f}%)")
        print(f"• Increased: {increased_6}/{len(subset)} ({increased_6/len(subset)*100:.1f}%)")
        print(f"• Unchanged: {unchanged_6}/{len(subset)} ({unchanged_6/len(subset)*100:.1f}%)")
    
    # Effect magnitude comparison
    print(f"\n⚡ EFFECT MAGNITUDE COMPARISON:")
    
    for error_type in ['Spelling/Grammar', 'Logical']:
        subset = df[df['error_type'] == error_type]
        
        large_changes_3 = len(subset[abs(subset['change_3_errors']) > 0.1])
        large_changes_6 = len(subset[abs(subset['change_6_errors']) > 0.1])
        
        print(f"\n{error_type} - Large changes (|change| > 0.1):")
        print(f"• 3 errors: {large_changes_3}/{len(subset)} ({large_changes_3/len(subset)*100:.1f}%)")
        print(f"• 6 errors: {large_changes_6}/{len(subset)} ({large_changes_6/len(subset)*100:.1f}%)")

def create_comparative_visualizations(df):
    """Create comparative visualizations"""
    
    print("\n🎨 Creating comparative visualizations...")
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("Set2")
    
    # Create figure with subplots
    fig = plt.figure(figsize=(20, 12))
    
    # 1. Side-by-side boxplots comparing error types
    ax1 = plt.subplot(2, 3, 1)
    
    spell_data = df[df['error_type'] == 'Spelling/Grammar']
    logic_data = df[df['error_type'] == 'Logical']
    
    data_to_plot = [
        spell_data['change_3_errors'].values,
        spell_data['change_6_errors'].values,
        logic_data['change_3_errors'].values,
        logic_data['change_6_errors'].values
    ]
    labels = ['Spell/Gram (3)', 'Spell/Gram (6)', 'Logical (3)', 'Logical (6)']
    
    plt.boxplot(data_to_plot, tick_labels=labels)
    plt.title('Confidence Changes by Error Type')
    plt.ylabel('Confidence Change')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    # 2. Violin plots showing distributions
    ax2 = plt.subplot(2, 3, 2)
    
    # Prepare data for violin plot
    plot_data = []
    plot_labels = []
    
    for error_type in ['Spelling/Grammar', 'Logical']:
        subset = df[df['error_type'] == error_type]
        plot_data.extend([subset['change_3_errors'].values, subset['change_6_errors'].values])
        plot_labels.extend([f'{error_type} (3)', f'{error_type} (6)'])
    
    positions = [1, 1.5, 3, 3.5]
    parts = plt.violinplot(plot_data, positions=positions, showmeans=True)
    
    plt.xticks(positions, plot_labels, rotation=45)
    plt.ylabel('Confidence Change')
    plt.title('Distribution Shapes by Error Type')
    plt.grid(True, alpha=0.3)
    
    # 3. Bar chart of means
    ax3 = plt.subplot(2, 3, 3)
    
    error_types = ['Spelling/Grammar', 'Logical']
    means_3 = [df[df['error_type'] == et]['change_3_errors'].mean() for et in error_types]
    means_6 = [df[df['error_type'] == et]['change_6_errors'].mean() for et in error_types]
    
    x = np.arange(len(error_types))
    width = 0.35
    
    plt.bar(x - width/2, means_3, width, label='3 errors', alpha=0.8)
    plt.bar(x + width/2, means_6, width, label='6 errors', alpha=0.8)
    
    plt.xlabel('Error Type')
    plt.ylabel('Mean Confidence Change')
    plt.title('Mean Confidence Changes')
    plt.xticks(x, error_types)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 4. Scatter plot comparing 3 vs 6 error effects
    ax4 = plt.subplot(2, 3, 4)
    
    colors = {'Spelling/Grammar': 'blue', 'Logical': 'red'}
    
    for error_type in ['Spelling/Grammar', 'Logical']:
        subset = df[df['error_type'] == error_type]
        plt.scatter(subset['change_3_errors'], subset['change_6_errors'], 
                   c=colors[error_type], alpha=0.6, label=error_type)
    
    plt.xlabel('Change with 3 Errors')
    plt.ylabel('Change with 6 Errors')
    plt.title('3-Error vs 6-Error Changes')
    plt.plot([-0.5, 0.5], [-0.5, 0.5], 'k--', alpha=0.5)  # y=x line
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 5. Histogram of absolute changes
    ax5 = plt.subplot(2, 3, 5)
    
    spell_abs_6 = abs(spell_data['change_6_errors'])
    logic_abs_6 = abs(logic_data['change_6_errors'])
    
    plt.hist([spell_abs_6, logic_abs_6], bins=20, alpha=0.7, 
             label=['Spelling/Grammar', 'Logical'])
    plt.xlabel('|Confidence Change| (6 errors)')
    plt.ylabel('Frequency')
    plt.title('Absolute Change Magnitudes')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 6. Effect size comparison
    ax6 = plt.subplot(2, 3, 6)
    
    # Calculate effect sizes (proportion with changes > threshold)
    thresholds = np.arange(0, 0.5, 0.05)
    
    spell_effects = []
    logic_effects = []
    
    for threshold in thresholds:
        spell_prop = len(spell_data[abs(spell_data['change_6_errors']) > threshold]) / len(spell_data)
        logic_prop = len(logic_data[abs(logic_data['change_6_errors']) > threshold]) / len(logic_data)
        
        spell_effects.append(spell_prop)
        logic_effects.append(logic_prop)
    
    plt.plot(thresholds, spell_effects, 'o-', label='Spelling/Grammar', linewidth=2)
    plt.plot(thresholds, logic_effects, 's-', label='Logical', linewidth=2)
    
    plt.xlabel('Change Threshold')
    plt.ylabel('Proportion of Samples Affected')
    plt.title('Effect Size Comparison (6 errors)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the comparison plot
    output_path = Path('figures')
    output_path.mkdir(exist_ok=True)
    plt.savefig(output_path / 'error_types_comparison.png', dpi=300, bbox_inches='tight')
    print(f"Comparison visualization saved to {output_path / 'error_types_comparison.png'}")
    
    plt.show()

def main():
    """Main function"""
    df = create_comparison_analysis()
    
    if df is not None:
        print(f"\n Comparative analysis complete!")
        print(f"Total samples analyzed: {len(df)}")
        
        # Print summary insights
        print(f"\n KEY INSIGHTS:")
        
        spell_data = df[df['error_type'] == 'Spelling/Grammar']
        logic_data = df[df['error_type'] == 'Logical']
        
        spell_mean_6 = spell_data['change_6_errors'].mean()
        logic_mean_6 = logic_data['change_6_errors'].mean()
        
        print(f"• Spelling/Grammar errors (6): Mean change = {spell_mean_6:.4f}")
        print(f"• Logical errors (6): Mean change = {logic_mean_6:.4f}")
        
        if abs(logic_mean_6) > abs(spell_mean_6):
            print(f"• Logical errors have {abs(logic_mean_6)/abs(spell_mean_6):.1f}x larger impact on confidence")
        else:
            print(f"• Spelling/Grammar errors have {abs(spell_mean_6)/abs(logic_mean_6):.1f}x larger impact on confidence")
        
        # Count large effects
        spell_large = len(spell_data[abs(spell_data['change_6_errors']) > 0.1])
        logic_large = len(logic_data[abs(logic_data['change_6_errors']) > 0.1])
        
        print(f"• Large effects (>0.1): Spelling/Grammar {spell_large}/{len(spell_data)} ({spell_large/len(spell_data)*100:.1f}%), Logical {logic_large}/{len(logic_data)} ({logic_large/len(logic_data)*100:.1f}%)")
    
    else:
        print(f"Error: Comparative analysis failed")

if __name__ == "__main__":
    main()