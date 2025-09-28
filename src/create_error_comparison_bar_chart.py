#!/usr/bin/env python3
"""
Create a bar chart comparing logical vs grammatical errors
showing decreased, unchanged, and increased counts
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def create_error_comparison_bar_chart():
    """Create bar chart comparing logical vs grammatical errors"""
    
    # Data from the comprehensive analysis output
    # 3 Logical Errors: Decreased: 29, Increased: 9, Unchanged: 62
    # 6 Grammatical Errors: Decreased: 23, Increased: 13, Unchanged: 64
    
    categories = ['Decreased', 'Unchanged', 'Increased']
    logical_3_counts = [29, 62, 9]  # Reordered to match categories
    grammatical_6_counts = [23, 64, 13]  # Reordered to match categories
    
    # Set up the plot
    plt.style.use('default')
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Set the width of the bars
    bar_width = 0.35
    x = np.arange(len(categories))
    
    # Create the bars
    bars1 = ax.bar(x - bar_width/2, logical_3_counts, bar_width, 
                   label='3 Logical Errors', color='#2E86AB', alpha=0.8)
    bars2 = ax.bar(x + bar_width/2, grammatical_6_counts, bar_width,
                   label='3 Grammatical Errors', color='#A23B72', alpha=0.8)
    
    # Customize the plot
    ax.set_xlabel('Confidence Change Direction', fontsize=14, fontweight='bold')
    ax.set_ylabel('Number of Samples', fontsize=14, fontweight='bold')
    ax.set_title('Comparison of Confidence Changes:\n3 Logical Errors vs 3 Grammatical Errors', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=12)
    ax.legend(fontsize=12, loc='upper right')
    
    # Add value labels on top of bars
    def add_value_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{int(height)}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),  # 3 points vertical offset
                       textcoords="offset points",
                       ha='center', va='bottom',
                       fontsize=11, fontweight='bold')
    
    add_value_labels(bars1)
    add_value_labels(bars2)
    
    # Add percentage labels below the count labels
    total_logical = sum(logical_3_counts)
    total_grammatical = sum(grammatical_6_counts)
    
    for i, (logical_count, grammatical_count) in enumerate(zip(logical_3_counts, grammatical_6_counts)):
        # Logical percentages
        logical_pct = (logical_count / total_logical) * 100
        ax.annotate(f'({logical_pct:.1f}%)',
                   xy=(x[i] - bar_width/2, logical_count),
                   xytext=(0, 18),  # Higher offset for percentage
                   textcoords="offset points",
                   ha='center', va='bottom',
                   fontsize=9, style='italic', color='#2E86AB')
        
        # Grammatical percentages
        grammatical_pct = (grammatical_count / total_grammatical) * 100
        ax.annotate(f'({grammatical_pct:.1f}%)',
                   xy=(x[i] + bar_width/2, grammatical_count),
                   xytext=(0, 18),  # Higher offset for percentage
                   textcoords="offset points",
                   ha='center', va='bottom',
                   fontsize=9, style='italic', color='#A23B72')
    
    # Add grid for better readability
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_axisbelow(True)
    
    # Set y-axis limits to accommodate labels
    ax.set_ylim(0, max(max(logical_3_counts), max(grammatical_6_counts)) * 1.15)
    
    # Add summary statistics as text box
    summary_text = (
        f"Total Samples: {total_logical} each\n"
        f"Logical 3 Errors: {logical_3_counts[0]} ↓, {logical_3_counts[2]} ↑, {logical_3_counts[1]} =\n"
        f"Grammatical 6 Errors: {grammatical_6_counts[0]} ↓, {grammatical_6_counts[2]} ↑, {grammatical_6_counts[1]} ="
    )
    
    # ax.text(0.02, 0.98, summary_text, transform=ax.transAxes, fontsize=10,
    #         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Adjust layout and save
    plt.tight_layout()
    
    # Save the plot
    output_path = 'figures/logical_vs_grammatical_error_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Bar chart saved as '{output_path}'")
    
    # Also create a version with different styling
    create_alternative_style_chart()
    
    plt.show()

def create_alternative_style_chart():
    """Create an alternative styled version of the chart"""
    
    # Same data
    categories = ['Decreased', 'Unchanged', 'Increased']
    logical_3_counts = [29, 62, 9]
    grammatical_6_counts = [23, 64, 13]
    
    # Set up seaborn style
    plt.style.use('seaborn-v0_8')
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Create grouped bar chart with seaborn colors
    bar_width = 0.35
    x = np.arange(len(categories))
    
    # Use a more professional color palette
    colors = ['#1f77b4', '#ff7f0e']  # Blue and orange
    
    bars1 = ax.bar(x - bar_width/2, logical_3_counts, bar_width, 
                   label='3 Logical Errors', color=colors[0], alpha=0.8, edgecolor='white', linewidth=1)
    bars2 = ax.bar(x + bar_width/2, grammatical_6_counts, bar_width,
                   label='3 Grammatical Errors', color=colors[1], alpha=0.8, edgecolor='white', linewidth=1)
    
    # Customize the plot
    ax.set_xlabel('Confidence Change Direction', fontsize=14, fontweight='bold')
    ax.set_ylabel('Number of Samples', fontsize=14, fontweight='bold')
    ax.set_title('Error Type Impact on Model Confidence\n(3 Logical vs 3 Grammatical Errors)', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=12)
    ax.legend(fontsize=12, loc='upper right', frameon=True, shadow=True)
    
    # Add value labels
    def add_value_labels_alt(bars, color):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{int(height)}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom',
                       fontsize=12, fontweight='bold', color=color)
    
    add_value_labels_alt(bars1, colors[0])
    add_value_labels_alt(bars2, colors[1])
    
    # Add subtle grid
    ax.grid(True, alpha=0.2, axis='y', linestyle='--')
    ax.set_axisbelow(True)
    
    # Set y-axis limits
    ax.set_ylim(0, max(max(logical_3_counts), max(grammatical_6_counts)) * 1.1)
    
    # Add key insights as annotation
    insights_text = (
        "Key Insights:\n"
        "• Logical errors cause more decreases (29% vs 23%)\n"
        "• Grammatical errors cause more increases (13% vs 9%)\n"
        "• Both error types mostly leave confidence unchanged"
    )
    
    ax.text(0.98, 0.98, insights_text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    
    # Save alternative version
    output_path_alt = 'figures/logical_vs_grammatical_error_comparison_alt.png'
    plt.savefig(output_path_alt, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Alternative bar chart saved as '{output_path_alt}'")
    
    plt.show()

if __name__ == "__main__":
    create_error_comparison_bar_chart()