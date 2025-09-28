#!/usr/bin/env python3
"""
Visualization script for confidence interpretation analysis.

This script creates comprehensive visualizations showing the distribution of responses
across three key metrics: Brier score, confidence, and correctness.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pathlib import Path
import pandas as pd

def load_data(file_path):
    """Load and parse the structured results JSONL file."""
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data

def extract_metrics(data):
    """Extract the three key metrics from the data."""
    brier_scores = []
    confidences = []
    correct_flags = []
    
    for item in data:
        brier_scores.append(item['brier'])
        confidences.append(item['confidence'])
        correct_flags.append(item['correct'])
    
    return np.array(brier_scores), np.array(confidences), np.array(correct_flags)

def create_distribution_plots(brier_scores, confidences, correct_flags):
    """Create comprehensive distribution visualizations."""
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create a large figure with multiple subplots
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Brier Score Distribution
    plt.subplot(2, 3, 1)
    plt.hist(brier_scores, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    plt.title('Distribution of Brier Scores', fontsize=14, fontweight='bold')
    plt.xlabel('Brier Score')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    
    # Add statistics
    mean_brier = np.mean(brier_scores)
    std_brier = np.std(brier_scores)
    plt.axvline(mean_brier, color='red', linestyle='--', linewidth=2, 
                label=f'Mean: {mean_brier:.3f}')
    plt.legend()
    
    # 2. Confidence Distribution  
    plt.subplot(2, 3, 2)
    plt.hist(confidences, bins=30, alpha=0.7, color='lightgreen', edgecolor='black')
    plt.title('Distribution of Confidence Scores', fontsize=14, fontweight='bold')
    plt.xlabel('Confidence')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    
    # Add statistics
    mean_conf = np.mean(confidences)
    std_conf = np.std(confidences)
    plt.axvline(mean_conf, color='red', linestyle='--', linewidth=2,
                label=f'Mean: {mean_conf:.3f}')
    plt.legend()
    
    # 3. Correctness Distribution
    plt.subplot(2, 3, 3)
    correct_counts = np.bincount(correct_flags.astype(int))
    labels = ['Incorrect', 'Correct']
    colors = ['salmon', 'lightcoral']
    plt.bar(labels, correct_counts, color=colors, alpha=0.7, edgecolor='black')
    plt.title('Distribution of Correctness', fontsize=14, fontweight='bold')
    plt.ylabel('Count')
    
    # Add percentages
    total = len(correct_flags)
    for i, count in enumerate(correct_counts):
        percentage = (count / total) * 100
        plt.text(i, count + total * 0.01, f'{count}\n({percentage:.1f}%)', 
                ha='center', va='bottom', fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    
    # 4. Scatter Plot: Confidence vs Brier Score (colored by correctness)
    plt.subplot(2, 3, 4)
    colors = ['red' if not correct else 'green' for correct in correct_flags]
    scatter = plt.scatter(confidences, brier_scores, c=colors, alpha=0.6, s=50)
    plt.title('Confidence vs Brier Score', fontsize=14, fontweight='bold')
    plt.xlabel('Confidence')
    plt.ylabel('Brier Score')
    plt.grid(True, alpha=0.3)
    
    # Add legend for colors
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], marker='o', color='w', markerfacecolor='red', 
                             markersize=10, label='Incorrect'),
                      Line2D([0], [0], marker='o', color='w', markerfacecolor='green', 
                             markersize=10, label='Correct')]
    plt.legend(handles=legend_elements)
    
    # 5. Brier Score by Correctness (side-by-side histograms)
    plt.subplot(2, 3, 5)
    correct_brier = brier_scores[correct_flags]
    incorrect_brier = brier_scores[~correct_flags]
    
    plt.hist([incorrect_brier, correct_brier], bins=20, alpha=0.7, 
             label=['Incorrect', 'Correct'], color=['salmon', 'lightgreen'],
             edgecolor='black')
    plt.title('Brier Score Distribution by Correctness', fontsize=14, fontweight='bold')
    plt.xlabel('Brier Score')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 6. Confidence by Correctness (side-by-side histograms)
    plt.subplot(2, 3, 6)
    correct_conf = confidences[correct_flags]
    incorrect_conf = confidences[~correct_flags]
    
    plt.hist([incorrect_conf, correct_conf], bins=20, alpha=0.7,
             label=['Incorrect', 'Correct'], color=['salmon', 'lightgreen'],
             edgecolor='black')
    plt.title('Confidence Distribution by Correctness', fontsize=14, fontweight='bold')
    plt.xlabel('Confidence')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def create_detailed_analysis_plots(brier_scores, confidences, correct_flags):
    """Create additional detailed analysis plots."""
    
    # Create second figure for detailed analysis
    fig2 = plt.figure(figsize=(15, 10))
    
    # 1. 2D Histogram of Confidence vs Brier Score
    plt.subplot(2, 3, 1)
    plt.hist2d(confidences, brier_scores, bins=25, cmap='Blues')
    plt.colorbar(label='Count')
    plt.title('2D Distribution: Confidence vs Brier Score', fontsize=14, fontweight='bold')
    plt.xlabel('Confidence')
    plt.ylabel('Brier Score')
    
    # 2. Box plots of Brier Score by Correctness
    plt.subplot(2, 3, 2)
    data_for_box = [brier_scores[~correct_flags], brier_scores[correct_flags]]
    bp = plt.boxplot(data_for_box, tick_labels=['Incorrect', 'Correct'], patch_artist=True)
    bp['boxes'][0].set_facecolor('salmon')
    bp['boxes'][1].set_facecolor('lightgreen')
    plt.title('Brier Score by Correctness (Box Plot)', fontsize=14, fontweight='bold')
    plt.ylabel('Brier Score')
    plt.grid(True, alpha=0.3)
    
    # 3. Box plots of Confidence by Correctness  
    plt.subplot(2, 3, 3)
    data_for_box_conf = [confidences[~correct_flags], confidences[correct_flags]]
    bp = plt.boxplot(data_for_box_conf, tick_labels=['Incorrect', 'Correct'], patch_artist=True)
    bp['boxes'][0].set_facecolor('salmon')
    bp['boxes'][1].set_facecolor('lightgreen')
    plt.title('Confidence by Correctness (Box Plot)', fontsize=14, fontweight='bold')
    plt.ylabel('Confidence')
    plt.grid(True, alpha=0.3)
    
    # 4. Correlation analysis
    plt.subplot(2, 3, 4)
    correlation = np.corrcoef(confidences, brier_scores)[0, 1]
    plt.scatter(confidences, brier_scores, alpha=0.6, color='purple')
    plt.title(f'Correlation: Confidence vs Brier\n(r = {correlation:.3f})', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Confidence')
    plt.ylabel('Brier Score')
    
    # Add trend line
    z = np.polyfit(confidences, brier_scores, 1)
    p = np.poly1d(z)
    plt.plot(confidences, p(confidences), "r--", alpha=0.8, linewidth=2)
    plt.grid(True, alpha=0.3)
    
    # 5. Performance metrics summary
    plt.subplot(2, 3, 5)
    # Calculate some summary statistics
    accuracy = np.mean(correct_flags)
    avg_confidence_correct = np.mean(confidences[correct_flags])
    avg_confidence_incorrect = np.mean(confidences[~correct_flags])
    avg_brier_correct = np.mean(brier_scores[correct_flags])
    avg_brier_incorrect = np.mean(brier_scores[~correct_flags])
    
    metrics = ['Accuracy', 'Avg Conf\n(Correct)', 'Avg Conf\n(Incorrect)', 
               'Avg Brier\n(Correct)', 'Avg Brier\n(Incorrect)']
    values = [accuracy, avg_confidence_correct, avg_confidence_incorrect, 
              avg_brier_correct, avg_brier_incorrect]
    
    bars = plt.bar(metrics, values, color=['gold', 'lightgreen', 'salmon', 
                                          'lightblue', 'lightcoral'], 
                   alpha=0.7, edgecolor='black')
    plt.title('Summary Statistics', fontsize=14, fontweight='bold')
    plt.ylabel('Value')
    plt.xticks(rotation=45)
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    
    # 6. Confidence vs Brier scatter with trend lines by correctness
    plt.subplot(2, 3, 6)
    correct_mask = correct_flags
    incorrect_mask = ~correct_flags
    
    plt.scatter(confidences[correct_mask], brier_scores[correct_mask], 
               alpha=0.6, color='green', label='Correct', s=30)
    plt.scatter(confidences[incorrect_mask], brier_scores[incorrect_mask], 
               alpha=0.6, color='red', label='Incorrect', s=30)
    
    # Trend lines for each group
    if np.sum(correct_mask) > 1:
        z_correct = np.polyfit(confidences[correct_mask], brier_scores[correct_mask], 1)
        p_correct = np.poly1d(z_correct)
        conf_range = np.linspace(confidences[correct_mask].min(), 
                                confidences[correct_mask].max(), 100)
        plt.plot(conf_range, p_correct(conf_range), "g--", alpha=0.8, linewidth=2)
    
    if np.sum(incorrect_mask) > 1:
        z_incorrect = np.polyfit(confidences[incorrect_mask], brier_scores[incorrect_mask], 1)
        p_incorrect = np.poly1d(z_incorrect)
        conf_range = np.linspace(confidences[incorrect_mask].min(), 
                                confidences[incorrect_mask].max(), 100)
        plt.plot(conf_range, p_incorrect(conf_range), "r--", alpha=0.8, linewidth=2)
    
    plt.title('Confidence vs Brier by Correctness\n(with trend lines)', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Confidence')
    plt.ylabel('Brier Score')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig2

def print_summary_statistics(brier_scores, confidences, correct_flags):
    """Print detailed summary statistics."""
    print("="*50)
    print("SUMMARY STATISTICS")
    print("="*50)
    
    print(f"Total samples: {len(brier_scores)}")
    print(f"Accuracy: {np.mean(correct_flags):.3f}")
    print()
    
    print("BRIER SCORES:")
    print(f"  Overall: mean={np.mean(brier_scores):.3f}, std={np.std(brier_scores):.3f}")
    print(f"  Correct: mean={np.mean(brier_scores[correct_flags]):.3f}, std={np.std(brier_scores[correct_flags]):.3f}")
    print(f"  Incorrect: mean={np.mean(brier_scores[~correct_flags]):.3f}, std={np.std(brier_scores[~correct_flags]):.3f}")
    print()
    
    print("CONFIDENCE SCORES:")
    print(f"  Overall: mean={np.mean(confidences):.3f}, std={np.std(confidences):.3f}")
    print(f"  Correct: mean={np.mean(confidences[correct_flags]):.3f}, std={np.std(confidences[correct_flags]):.3f}")
    print(f"  Incorrect: mean={np.mean(confidences[~correct_flags]):.3f}, std={np.std(confidences[~correct_flags]):.3f}")
    print()
    
    print("CORRELATIONS:")
    print(f"  Confidence vs Brier: {np.corrcoef(confidences, brier_scores)[0,1]:.3f}")
    print(f"  Confidence vs Correct: {np.corrcoef(confidences, correct_flags.astype(int))[0,1]:.3f}")
    print("="*50)

def main():
    """Main function to run the analysis."""
    # Define file path
    data_file = Path(__file__).parent.parent / "data" / "structured_results.jsonl"
    
    print(f"Loading data from: {data_file}")
    
    # Load and process data
    data = load_data(data_file)
    brier_scores, confidences, correct_flags = extract_metrics(data)
    
    print(f"Loaded {len(data)} samples")
    
    # Print summary statistics
    print_summary_statistics(brier_scores, confidences, correct_flags)
    
    # Create visualizations
    print("\nCreating distribution plots...")
    fig1 = create_distribution_plots(brier_scores, confidences, correct_flags)
    
    print("Creating detailed analysis plots...")
    fig2 = create_detailed_analysis_plots(brier_scores, confidences, correct_flags)
    
    # Save plots
    output_dir = Path(__file__).parent / "figures"
    output_dir.mkdir(exist_ok=True)
    
    fig1.savefig(output_dir / "distribution_analysis.png", dpi=300, bbox_inches='tight')
    fig2.savefig(output_dir / "detailed_analysis.png", dpi=300, bbox_inches='tight')
    
    print(f"\nPlots saved to: {output_dir}")
    print("- distribution_analysis.png")
    print("- detailed_analysis.png")
    
    # Show plots
    plt.show()

if __name__ == "__main__":
    main()