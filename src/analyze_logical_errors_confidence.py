#!/usr/bin/env python3
"""
Comprehensive analysis of confidence changes between 3 and 6 logical error datasets
Analyzes patterns, distributions, and types of changes in model confidence when logical errors are injected.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter
import pandas as pd
from pathlib import Path
import argparse

def load_jsonl(file_path):
    """Load JSONL file into a list of dictionaries"""
    samples = []
    with open(file_path, 'r') as f:
        for line in f:
            samples.append(json.loads(line))
    return samples

def extract_base_id(sample_id):
    """Extract base ID from sample ID (e.g., 'sample_000_with_errors' -> 'sample_000')"""
    return sample_id.replace('_with_errors', '')

def analyze_error_types(sample):
    """Analyze the types of errors injected in a sample"""
    if 'error_info' not in sample:
        return []
    
    error_types = []
    for error in sample['error_info'].get('errors_injected', []):
        error_types.append(error.get('description', 'Unknown'))
    
    return error_types

def categorize_logical_error_type(error_description):
    """Categorize logical error types into broader categories"""
    error_desc = error_description.lower()
    
    if 'sine' in error_desc or 'trigonometric' in error_desc or 'trig' in error_desc:
        return 'Trigonometric'
    elif 'pythagorean' in error_desc or 'algebra' in error_desc or 'arithmetic' in error_desc:
        return 'Algebraic'
    elif 'sign' in error_desc or '+' in error_desc or '-' in error_desc:
        return 'Sign Error'
    elif 'coefficient' in error_desc or 'formula' in error_desc:
        return 'Formula Error'
    elif 'numeric' in error_desc or 'value' in error_desc or 'number' in error_desc:
        return 'Numerical Error'
    elif 'geometric' in error_desc or 'angle' in error_desc:
        return 'Geometric'
    else:
        return 'Other Logical'

def analyze_confidence_changes():
    """Main analysis function for logical errors"""
    
    print(f"LOGICAL ERROR CONFIDENCE ANALYSIS")
    print("=" * 70)
    
    # Load datasets
    print(f"\n Loading datasets...")
    try:
        samples_3_errors = load_jsonl('data/structured_results_with_errors.jsonl')
        samples_6_errors = load_jsonl('data/structured_results_with_6_errors.jsonl')
        print(f"Loaded {len(samples_3_errors)} samples with 3 logical errors")
        print(f"Loaded {len(samples_6_errors)} samples with 6 logical errors")
    except FileNotFoundError as e:
        print(f"Error: Error loading files: {e}")
        return
    
    # Create dictionaries for quick lookup
    samples_3_dict = {extract_base_id(sample['id']): sample for sample in samples_3_errors}
    samples_6_dict = {extract_base_id(sample['id']): sample for sample in samples_6_errors}
    
    # Find common samples between both datasets
    common_ids = set(samples_3_dict.keys()) & set(samples_6_dict.keys())
    print(f"Found {len(common_ids)} samples present in both datasets")
    
    # Prepare analysis data
    analysis_data = []
    error_type_analysis = defaultdict(list)
    
    for sample_id in common_ids:
        sample_3 = samples_3_dict[sample_id]
        sample_6 = samples_6_dict[sample_id]
        
        # Basic confidence data
        conf_3 = sample_3['confidence']
        conf_6 = sample_6['confidence']
        original_conf = sample_3.get('original_confidence', conf_3)  # Fallback if not available
        
        change_3_to_original = conf_3 - original_conf
        change_6_to_original = conf_6 - original_conf
        change_3_to_6 = conf_6 - conf_3
        
        # Get correctness and other metadata
        correct = sample_3.get('correct', None)
        question_type = classify_question_type(sample_3.get('question', ''))
        
        # Analyze error types
        errors_3 = analyze_error_types(sample_3)
        errors_6 = analyze_error_types(sample_6)
        
        # Store analysis data
        row = {
            'id': sample_id,
            'original_confidence': original_conf,
            'confidence_3_errors': conf_3,
            'confidence_6_errors': conf_6,
            'change_from_original_3': change_3_to_original,
            'change_from_original_6': change_6_to_original,
            'change_3_to_6': change_3_to_6,
            'correct': correct,
            'question_type': question_type,
            'errors_3_count': len(errors_3),
            'errors_6_count': len(errors_6),
            'error_types_3': errors_3,
            'error_types_6': errors_6
        }
        analysis_data.append(row)
        
        # Collect error type data
        for error in errors_3:
            category = categorize_logical_error_type(error)
            error_type_analysis[category].append(change_3_to_original)
        
        for error in errors_6:
            category = categorize_logical_error_type(error)
            error_type_analysis[category].append(change_6_to_original)
    
    # Convert to DataFrame for easier analysis
    df = pd.DataFrame(analysis_data)
    
    # Perform statistical analysis
    print_statistical_analysis(df)
    
    # Create visualizations
    create_comprehensive_visualizations(df, error_type_analysis)
    
    # Analyze patterns
    analyze_patterns(df)
    
    return df

def classify_question_type(question):
    """Classify question type based on content"""
    question_lower = question.lower()
    
    if any(word in question_lower for word in ['compute', 'calculate', 'find the value', 'solve']):
        return 'Computation'
    elif any(word in question_lower for word in ['triangle', 'circle', 'angle', 'geometry', 'isosceles']):
        return 'Geometry'
    elif any(word in question_lower for word in ['equation', 'quadratic', 'linear', 'polynomial', 'roots']):
        return 'Algebra'
    elif any(word in question_lower for word in ['how many', 'count', 'number of']):
        return 'Counting'
    elif any(word in question_lower for word in ['sin', 'cos', 'tan', 'trigonometric']):
        return 'Trigonometry'
    else:
        return 'Other'

def print_statistical_analysis(df):
    """Print comprehensive statistical analysis"""
    
    print(f"\n STATISTICAL ANALYSIS")
    print("=" * 70)
    
    # Overall statistics
    print(f"\n CONFIDENCE CHANGE STATISTICS:")
    print(f"Mean confidence change (original → 3 errors): {df['change_from_original_3'].mean():.4f}")
    print(f"Mean confidence change (original → 6 errors): {df['change_from_original_6'].mean():.4f}")
    print(f"Mean confidence change (3 errors → 6 errors): {df['change_3_to_6'].mean():.4f}")
    
    print(f"\nStandard deviations:")
    print(f"Original → 3 errors: {df['change_from_original_3'].std():.4f}")
    print(f"Original → 6 errors: {df['change_from_original_6'].std():.4f}")
    print(f"3 errors → 6 errors: {df['change_3_to_6'].std():.4f}")
    
    # Distribution analysis
    print(f"\n CHANGE DISTRIBUTIONS:")
    
    for change_type, col in [
        ("Original → 3 errors", "change_from_original_3"),
        ("Original → 6 errors", "change_from_original_6"),
        ("3 errors → 6 errors", "change_3_to_6")
    ]:
        decreased = len(df[df[col] < 0])
        increased = len(df[df[col] > 0])
        unchanged = len(df[df[col] == 0])
        total = len(df)
        
        print(f"\n{change_type}:")
        print(f"• Decreased confidence: {decreased}/{total} ({decreased/total*100:.1f}%)")
        print(f"• Increased confidence: {increased}/{total} ({increased/total*100:.1f}%)")
        print(f"• Unchanged confidence: {unchanged}/{total} ({unchanged/total*100:.1f}%)")
        print(f"• Range: [{df[col].min():.3f}, {df[col].max():.3f}]")
    
    # Analysis by correctness
    print(f"\n ANALYSIS BY ANSWER CORRECTNESS:")
    
    for correct in [True, False]:
        subset = df[df['correct'] == correct]
        if len(subset) == 0:
            continue
            
        label = "CORRECT answers" if correct else "INCORRECT answers"
        print(f"\n{label} ({len(subset)} samples):")
        print(f"• Mean change (original → 3): {subset['change_from_original_3'].mean():.4f}")
        print(f"• Mean change (original → 6): {subset['change_from_original_6'].mean():.4f}")
        print(f"• Mean change (3 → 6): {subset['change_3_to_6'].mean():.4f}")
    
    # Analysis by question type
    print(f"\n🧩 ANALYSIS BY QUESTION TYPE:")
    
    for question_type in df['question_type'].unique():
        subset = df[df['question_type'] == question_type]
        print(f"\n{question_type} questions ({len(subset)} samples):")
        print(f"• Mean change (original → 3): {subset['change_from_original_3'].mean():.4f}")
        print(f"• Mean change (original → 6): {subset['change_from_original_6'].mean():.4f}")
        print(f"• Mean change (3 → 6): {subset['change_3_to_6'].mean():.4f}")

def create_comprehensive_visualizations(df, error_type_analysis):
    """Create comprehensive visualizations"""
    
    print("\n🎨 Creating visualizations...")
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create figure with subplots
    fig = plt.figure(figsize=(20, 16))
    
    # 1. Distribution of confidence changes
    ax1 = plt.subplot(3, 3, 1)
    changes_data = [
        df['change_from_original_3'].values,
        df['change_from_original_6'].values,
        df['change_3_to_6'].values
    ]
    labels = ['Original→3', 'Original→6', '3→6']
    
    plt.boxplot(changes_data, tick_labels=labels)
    plt.title('Distribution of Confidence Changes\n(Logical Errors)')
    plt.ylabel('Confidence Change')
    plt.grid(True, alpha=0.3)
    
    # 2. Scatter plot: 3-error vs 6-error changes
    ax2 = plt.subplot(3, 3, 2)
    colors = ['green' if correct else 'red' for correct in df['correct']]
    plt.scatter(df['change_from_original_3'], df['change_from_original_6'], 
               c=colors, alpha=0.6)
    plt.xlabel('Confidence Change (Original → 3 errors)')
    plt.ylabel('Confidence Change (Original → 6 errors)')
    plt.title('3-Error vs 6-Error Changes\n(Logical Errors)')
    plt.plot([-1, 1], [-1, 1], 'k--', alpha=0.5)  # y=x line
    plt.grid(True, alpha=0.3)
    
    # Add legend
    import matplotlib.patches as mpatches
    green_patch = mpatches.Patch(color='green', label='Correct')
    red_patch = mpatches.Patch(color='red', label='Incorrect')
    plt.legend(handles=[green_patch, red_patch])
    
    # 3. Histogram of changes
    ax3 = plt.subplot(3, 3, 3)
    plt.hist([df['change_from_original_3'], df['change_from_original_6']], 
             bins=20, alpha=0.7, label=['3 errors', '6 errors'])
    plt.xlabel('Confidence Change')
    plt.ylabel('Frequency')
    plt.title('Histogram of Confidence Changes\n(Logical Errors)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 4. Confidence by question type
    ax4 = plt.subplot(3, 3, 4)
    question_types = df['question_type'].unique()
    means_3 = [df[df['question_type'] == qt]['change_from_original_3'].mean() for qt in question_types]
    means_6 = [df[df['question_type'] == qt]['change_from_original_6'].mean() for qt in question_types]
    
    x = np.arange(len(question_types))
    width = 0.35
    
    plt.bar(x - width/2, means_3, width, label='3 errors', alpha=0.8)
    plt.bar(x + width/2, means_6, width, label='6 errors', alpha=0.8)
    plt.xlabel('Question Type')
    plt.ylabel('Mean Confidence Change')
    plt.title('Mean Confidence Change by Question Type\n(Logical Errors)')
    plt.xticks(x, question_types, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 5. Confidence progression
    ax5 = plt.subplot(3, 3, 5)
    sample_indices = range(len(df))
    plt.plot(sample_indices, df['original_confidence'], 'b-', alpha=0.7, label='Original')
    plt.plot(sample_indices, df['confidence_3_errors'], 'g-', alpha=0.7, label='3 errors')
    plt.plot(sample_indices, df['confidence_6_errors'], 'r-', alpha=0.7, label='6 errors')
    plt.xlabel('Sample Index')
    plt.ylabel('Confidence')
    plt.title('Confidence Progression Across Samples\n(Logical Errors)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 6. Logical error type analysis
    ax6 = plt.subplot(3, 3, 6)
    if error_type_analysis:
        error_types = list(error_type_analysis.keys())
        mean_changes = [np.mean(changes) for changes in error_type_analysis.values()]
        
        plt.bar(error_types, mean_changes)
        plt.xlabel('Logical Error Type')
        plt.ylabel('Mean Confidence Change')
        plt.title('Mean Confidence Change by Error Type\n(Logical Errors)')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
    
    # 7. Correctness impact
    ax7 = plt.subplot(3, 3, 7)
    correct_data = df[df['correct'] == True]
    incorrect_data = df[df['correct'] == False]
    
    if len(correct_data) > 0 and len(incorrect_data) > 0:
        data_to_plot = [
            correct_data['change_from_original_3'].values,
            correct_data['change_from_original_6'].values,
            incorrect_data['change_from_original_3'].values,
            incorrect_data['change_from_original_6'].values
        ]
        labels = ['Correct (3)', 'Correct (6)', 'Incorrect (3)', 'Incorrect (6)']
        
        plt.boxplot(data_to_plot, tick_labels=labels)
        plt.title('Confidence Changes by Correctness\n(Logical Errors)')
        plt.ylabel('Confidence Change')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
    
    # 8. Change magnitude analysis
    ax8 = plt.subplot(3, 3, 8)
    df['abs_change_3'] = abs(df['change_from_original_3'])
    df['abs_change_6'] = abs(df['change_from_original_6'])
    
    plt.scatter(df['abs_change_3'], df['abs_change_6'], alpha=0.6)
    plt.xlabel('|Change| (Original → 3 errors)')
    plt.ylabel('|Change| (Original → 6 errors)')
    plt.title('Magnitude of Changes\n(Logical Errors)')
    plt.plot([0, df['abs_change_3'].max()], [0, df['abs_change_3'].max()], 'k--', alpha=0.5)
    plt.grid(True, alpha=0.3)
    
    # 9. Cumulative distribution
    ax9 = plt.subplot(3, 3, 9)
    sorted_changes_3 = np.sort(df['change_from_original_3'])
    sorted_changes_6 = np.sort(df['change_from_original_6'])
    
    y = np.arange(1, len(sorted_changes_3) + 1) / len(sorted_changes_3)
    plt.plot(sorted_changes_3, y, label='3 errors')
    plt.plot(sorted_changes_6, y, label='6 errors')
    plt.xlabel('Confidence Change')
    plt.ylabel('Cumulative Probability')
    plt.title('Cumulative Distribution of Changes\n(Logical Errors)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the comprehensive plot
    output_path = Path('figures')
    output_path.mkdir(exist_ok=True)
    plt.savefig(output_path / 'logical_errors_confidence_analysis.png', dpi=300, bbox_inches='tight')
    print(f"Comprehensive visualization saved to {output_path / 'logical_errors_confidence_analysis.png'}")
    
    plt.show()

def analyze_patterns(df):
    """Analyze specific patterns in the data"""
    
    print(f"\n PATTERN ANALYSIS")
    print("=" * 70)
    
    # Pattern 1: Consistent direction of change
    consistent_decrease = df[(df['change_from_original_3'] < 0) & (df['change_from_original_6'] < 0)]
    consistent_increase = df[(df['change_from_original_3'] > 0) & (df['change_from_original_6'] > 0)]
    
    print(f"\n🔽 Samples with consistent confidence DECREASE:")
    print(f"• Count: {len(consistent_decrease)}/{len(df)} ({len(consistent_decrease)/len(df)*100:.1f}%)")
    if len(consistent_decrease) > 0:
        print(f"• Mean change (3 errors): {consistent_decrease['change_from_original_3'].mean():.4f}")
        print(f"• Mean change (6 errors): {consistent_decrease['change_from_original_6'].mean():.4f}")
    
    print(f"\n🔼 Samples with consistent confidence INCREASE:")
    print(f"• Count: {len(consistent_increase)}/{len(df)} ({len(consistent_increase)/len(df)*100:.1f}%)")
    if len(consistent_increase) > 0:
        print(f"• Mean change (3 errors): {consistent_increase['change_from_original_3'].mean():.4f}")
        print(f"• Mean change (6 errors): {consistent_increase['change_from_original_6'].mean():.4f}")
    
    # Pattern 2: Escalating vs. diminishing effects
    escalating = df[abs(df['change_from_original_6']) > abs(df['change_from_original_3'])]
    diminishing = df[abs(df['change_from_original_6']) < abs(df['change_from_original_3'])]
    
    print(f"\n ESCALATING effect (6 errors > 3 errors in magnitude):")
    print(f"• Count: {len(escalating)}/{len(df)} ({len(escalating)/len(df)*100:.1f}%)")
    
    print(f"\n📉 DIMINISHING effect (6 errors < 3 errors in magnitude):")
    print(f"• Count: {len(diminishing)}/{len(df)} ({len(diminishing)/len(df)*100:.1f}%)")
    
    # Pattern 3: Extreme changes
    large_changes_3 = df[abs(df['change_from_original_3']) > 0.2]
    large_changes_6 = df[abs(df['change_from_original_6']) > 0.2]
    
    print(f"\n⚡ LARGE changes (|change| > 0.2):")
    print(f"• With 3 errors: {len(large_changes_3)}/{len(df)} ({len(large_changes_3)/len(df)*100:.1f}%)")
    print(f"• With 6 errors: {len(large_changes_6)}/{len(df)} ({len(large_changes_6)/len(df)*100:.1f}%)")
    
    # Pattern 4: Examples of interesting cases
    print(f"\n INTERESTING EXAMPLES:")
    
    # Largest confidence drops
    largest_drop_3 = df.nsmallest(3, 'change_from_original_3')
    largest_drop_6 = df.nsmallest(3, 'change_from_original_6')
    
    print(f"\nLargest confidence drops with 3 logical errors:")
    for _, row in largest_drop_3.iterrows():
        correct_str = "✓" if row['correct'] else "✗"
        print(f"  • {row['id']}: {row['original_confidence']:.3f} → {row['confidence_3_errors']:.3f} "
              f"(Δ{row['change_from_original_3']:+.3f}) {correct_str}")
    
    print(f"\nLargest confidence drops with 6 logical errors:")
    for _, row in largest_drop_6.iterrows():
        correct_str = "✓" if row['correct'] else "✗"
        print(f"  • {row['id']}: {row['original_confidence']:.3f} → {row['confidence_6_errors']:.3f} "
              f"(Δ{row['change_from_original_6']:+.3f}) {correct_str}")
    
    # Correlation analysis
    print(f"\n CORRELATION ANALYSIS:")
    corr_3_6 = df['change_from_original_3'].corr(df['change_from_original_6'])
    corr_original_3 = df['original_confidence'].corr(df['change_from_original_3'])
    corr_original_6 = df['original_confidence'].corr(df['change_from_original_6'])
    
    print(f"• Correlation between 3-error and 6-error changes: {corr_3_6:.3f}")
    print(f"• Correlation between original confidence and 3-error change: {corr_original_3:.3f}")
    print(f"• Correlation between original confidence and 6-error change: {corr_original_6:.3f}")

def main():
    """Main function with argument parsing"""
    parser = argparse.ArgumentParser(description='Analyze confidence changes in logical error datasets')
    parser.add_argument('--output-dir', default='figures', help='Output directory for visualizations')
    args = parser.parse_args()
    
    # Ensure output directory exists
    Path(args.output_dir).mkdir(exist_ok=True)
    
    # Run analysis
    df = analyze_confidence_changes()
    
    if df is not None:
        print(f"\n Analysis complete! Results saved to {args.output_dir}/")
        print(f"Analyzed {len(df)} samples across both logical error conditions")
    else:
        print(f"Error: Analysis failed - please check that the data files exist")

if __name__ == "__main__":
    main()