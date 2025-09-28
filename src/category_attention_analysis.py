#!/usr/bin/env python3

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd
from collections import Counter, defaultdict
from typing import Dict, List, Set

def load_categorized_data():
    """Load the categorized structured results data."""
    categorized_data = {}
    with open('/home/ubuntu/ray/confidinterp/data/structured_results_categorized.jsonl', 'r') as f:
        for line in f:
            sample = json.loads(line.strip())
            categorized_data[sample['id']] = sample
    return categorized_data

def load_attention_data():
    """Load the attention analysis data."""
    with open('/home/ubuntu/ray/confidinterp/data/enhanced_attention_analysis_all_samples.json', 'r') as f:
        attention_data = json.load(f)
    
    # Convert to lookup dictionary
    attention_lookup = {sample['id']: sample for sample in attention_data}
    return attention_lookup

def get_top_k_sentences(importance_dict, k):
    """Get the indices of top k most important sentences."""
    if not importance_dict:
        return set()
    
    # Convert string keys to integers and sort by importance
    importance_items = [(int(idx), score) for idx, score in importance_dict.items()]
    importance_items.sort(key=lambda x: x[1], reverse=True)
    
    # Get top k indices
    top_k_indices = set([idx for idx, _ in importance_items[:k]])
    return top_k_indices

def get_sentence_categories(sentence_spans, sentence_indices):
    """Get all function tags for the given sentence indices."""
    categories = []
    
    for idx in sentence_indices:
        if idx < len(sentence_spans):
            span = sentence_spans[idx]
            function_tags = span.get('function_tags', ['unknown'])
            categories.extend(function_tags)
    
    return categories

def analyze_category_attention(categorized_data, attention_data):
    """Analyze which categories each attention type focuses on."""
    
    # Store results for each k and attention type
    results = {
        'answer': {k: [] for k in range(1, 6)},
        'confidence': {k: [] for k in range(1, 6)},
        'analysis': {k: [] for k in range(1, 6)}
    }
    
    for sample_id, cat_sample in categorized_data.items():
        if sample_id not in attention_data:
            print(f"Warning: {sample_id} not found in attention data")
            continue
            
        att_sample = attention_data[sample_id]
        
        # Get importance dictionaries
        answer_importance = att_sample.get('answer_sentence_importance', {})
        confidence_importance = att_sample.get('confidence_sentence_importance', {})
        analysis_importance = att_sample.get('analysis_sentence_importance', {})
        
        # Get sentence spans with categories
        reasoning_spans = cat_sample.get('reasoning_sentence_spans', [])
        
        # For each k value
        for k in range(1, 6):
            # Get top k sentences for each attention type
            top_k_answer = get_top_k_sentences(answer_importance, k)
            top_k_confidence = get_top_k_sentences(confidence_importance, k)
            top_k_analysis = get_top_k_sentences(analysis_importance, k)
            
            # Get categories for each attention type
            answer_categories = get_sentence_categories(reasoning_spans, top_k_answer)
            confidence_categories = get_sentence_categories(reasoning_spans, top_k_confidence)
            analysis_categories = get_sentence_categories(reasoning_spans, top_k_analysis)
            
            # Store results
            results['answer'][k].extend(answer_categories)
            results['confidence'][k].extend(confidence_categories)
            results['analysis'][k].extend(analysis_categories)
    
    return results

def count_category_frequencies(results):
    """Count category frequencies for each attention type and k value."""
    category_counts = {}
    
    for attention_type in ['answer', 'confidence', 'analysis']:
        category_counts[attention_type] = {}
        for k in range(1, 6):
            category_counts[attention_type][k] = Counter(results[attention_type][k])
    
    return category_counts

def get_top_categories(category_counts, top_n=8):
    """Get the top N categories for each attention type and k value."""
    top_categories = {}
    
    for attention_type in ['answer', 'confidence', 'analysis']:
        top_categories[attention_type] = {}
        for k in range(1, 6):
            counts = category_counts[attention_type][k]
            top_categories[attention_type][k] = counts.most_common(top_n)
    
    return top_categories

def create_category_plots(top_categories, category_counts):
    """Create comprehensive plots showing category attention patterns."""
    
    # Get all unique categories across all attention types and k values
    all_categories = set()
    for attention_type in ['answer', 'confidence', 'analysis']:
        for k in range(1, 6):
            for category, _ in top_categories[attention_type][k]:
                all_categories.add(category)
    
    all_categories = sorted(list(all_categories))
    
    # Define colors for consistency
    colors = {
        'answer': '#e74c3c',      # Red
        'confidence': '#3498db',   # Blue  
        'analysis': '#2ecc71'      # Green
    }
    
    # Create a plot for each k value
    for k in range(1, 6):
        fig, axes = plt.subplots(1, 3, figsize=(20, 8))
        fig.suptitle(f'Top Sentence Categories by Attention Type (K={k})', fontsize=16, fontweight='bold')
        
        attention_types = ['answer', 'confidence', 'analysis']
        
        for i, attention_type in enumerate(attention_types):
            ax = axes[i]
            
            # Get top categories and their counts
            top_cats = top_categories[attention_type][k]
            categories = [cat for cat, _ in top_cats]
            counts = [count for _, count in top_cats]
            
            # Create horizontal bar plot
            bars = ax.barh(range(len(categories)), counts, color=colors[attention_type], alpha=0.7)
            
            # Customize the plot
            ax.set_yticks(range(len(categories)))
            ax.set_yticklabels(categories, fontsize=10)
            ax.set_xlabel('Frequency', fontsize=12)
            ax.set_title(f'{attention_type.title()} Attention', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='x')
            
            # Add count labels on bars
            for j, (bar, count) in enumerate(zip(bars, counts)):
                ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, 
                       str(count), ha='left', va='center', fontsize=9)
            
            # Invert y-axis to show highest counts at top
            ax.invert_yaxis()
        
        plt.tight_layout()
        plt.savefig(f'/home/ubuntu/ray/confidinterp/figures/category_attention_k{k}.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()

def create_comparison_heatmap(category_counts):
    """Create a heatmap comparing categories across attention types and k values."""
    
    # Get all categories
    all_categories = set()
    for attention_type in ['answer', 'confidence', 'analysis']:
        for k in range(1, 6):
            all_categories.update(category_counts[attention_type][k].keys())
    
    all_categories = sorted(list(all_categories))
    
    # Create data matrix for heatmap
    data_matrices = {}
    
    for attention_type in ['answer', 'confidence', 'analysis']:
        matrix = np.zeros((len(all_categories), 5))  # 5 k values
        
        for k_idx, k in enumerate(range(1, 6)):
            counts = category_counts[attention_type][k]
            total_counts = sum(counts.values()) if counts.values() else 1
            
            for cat_idx, category in enumerate(all_categories):
                # Use normalized frequencies (proportions)
                if category in counts:
                    matrix[cat_idx, k_idx] = counts[category] / total_counts
        
        data_matrices[attention_type] = matrix
    
    # Create heatmaps
    fig, axes = plt.subplots(1, 3, figsize=(24, 12))
    fig.suptitle('Category Attention Heatmaps (Normalized Frequencies)', fontsize=16, fontweight='bold')
    
    for i, attention_type in enumerate(['answer', 'confidence', 'analysis']):
        ax = axes[i]
        
        # Create heatmap
        im = ax.imshow(data_matrices[attention_type], cmap='YlOrRd', aspect='auto')
        
        # Set labels
        ax.set_xticks(range(5))
        ax.set_xticklabels([f'k={k}' for k in range(1, 6)])
        ax.set_yticks(range(len(all_categories)))
        ax.set_yticklabels(all_categories, fontsize=10)
        ax.set_title(f'{attention_type.title()} Attention', fontsize=14, fontweight='bold')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Normalized Frequency', rotation=270, labelpad=15)
    
    plt.tight_layout()
    plt.savefig('/home/ubuntu/ray/confidinterp/figures/category_attention_heatmap.png', 
               dpi=300, bbox_inches='tight')
    plt.show()

def create_category_evolution_plot(category_counts):
    """Create plots showing how category attention evolves with k."""
    
    # Get top categories overall
    all_counts = Counter()
    for attention_type in ['answer', 'confidence', 'analysis']:
        for k in range(1, 6):
            all_counts.update(category_counts[attention_type][k])
    
    top_overall_categories = [cat for cat, _ in all_counts.most_common(8)]
    
    # Create evolution plots
    fig, axes = plt.subplots(2, 4, figsize=(20, 12))
    axes = axes.flatten()
    
    colors = {
        'answer': '#e74c3c',
        'confidence': '#3498db', 
        'analysis': '#2ecc71'
    }
    
    for i, category in enumerate(top_overall_categories):
        ax = axes[i]
        
        for attention_type in ['answer', 'confidence', 'analysis']:
            k_values = range(1, 6)
            frequencies = []
            
            for k in k_values:
                counts = category_counts[attention_type][k]
                total = sum(counts.values()) if counts.values() else 1
                freq = counts.get(category, 0) / total
                frequencies.append(freq)
            
            ax.plot(k_values, frequencies, marker='o', linewidth=2, 
                   label=attention_type.title(), color=colors[attention_type])
        
        ax.set_title(f'{category}', fontsize=12, fontweight='bold')
        ax.set_xlabel('K (Top K Sentences)')
        ax.set_ylabel('Normalized Frequency')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xticks(range(1, 6))
    
    plt.suptitle('Category Attention Evolution Across K Values', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('/home/ubuntu/ray/confidinterp/figures/category_attention_evolution.png', 
               dpi=300, bbox_inches='tight')
    plt.show()

def print_category_summary(category_counts, top_categories):
    """Print a comprehensive summary of category attention patterns."""
    
    print("="*80)
    print("SENTENCE CATEGORY ATTENTION ANALYSIS")
    print("="*80)
    
    # Overall statistics
    print(f"\nOverall Statistics:")
    print("-" * 50)
    
    total_samples = 0
    for attention_type in ['answer', 'confidence', 'analysis']:
        for k in range(1, 6):
            counts = category_counts[attention_type][k]
            sample_count = sum(counts.values())
            if sample_count > total_samples:
                total_samples = sample_count
            break
        break
    
    print(f"Total attention instances analyzed: {total_samples}")
    
    # Top categories by attention type for k=3 (representative)
    k = 3
    print(f"\nTop Categories by Attention Type (K={k}):")
    print("-" * 60)
    
    for attention_type in ['answer', 'confidence', 'analysis']:
        print(f"\n{attention_type.upper()} ATTENTION:")
        top_cats = top_categories[attention_type][k][:5]
        for i, (category, count) in enumerate(top_cats, 1):
            total = sum(category_counts[attention_type][k].values())
            percentage = (count / total) * 100 if total > 0 else 0
            print(f"  {i}. {category}: {count} ({percentage:.1f}%)")
    
    # Category overlap analysis
    print(f"\nCategory Overlap Analysis (K={k}):")
    print("-" * 50)
    
    answer_cats = set([cat for cat, _ in top_categories['answer'][k][:5]])
    confidence_cats = set([cat for cat, _ in top_categories['confidence'][k][:5]])
    analysis_cats = set([cat for cat, _ in top_categories['analysis'][k][:5]])
    
    answer_confidence_overlap = len(answer_cats.intersection(confidence_cats))
    answer_analysis_overlap = len(answer_cats.intersection(analysis_cats))
    confidence_analysis_overlap = len(confidence_cats.intersection(analysis_cats))
    all_three_overlap = len(answer_cats.intersection(confidence_cats).intersection(analysis_cats))
    
    print(f"Answer-Confidence overlap: {answer_confidence_overlap}/5 categories")
    print(f"Answer-Analysis overlap: {answer_analysis_overlap}/5 categories")
    print(f"Confidence-Analysis overlap: {confidence_analysis_overlap}/5 categories")
    print(f"All three overlap: {all_three_overlap}/5 categories")
    
    # Evolution insights
    print(f"\nCategory Evolution Insights:")
    print("-" * 40)
    
    # Find categories that consistently appear across k values
    consistent_categories = {}
    for attention_type in ['answer', 'confidence', 'analysis']:
        consistent_categories[attention_type] = []
        
        # Get categories that appear in top 5 for all k values
        k_top_sets = []
        for k in range(1, 6):
            top_cats = set([cat for cat, _ in top_categories[attention_type][k][:5]])
            k_top_sets.append(top_cats)
        
        # Find intersection
        consistent = k_top_sets[0]
        for cat_set in k_top_sets[1:]:
            consistent = consistent.intersection(cat_set)
        
        consistent_categories[attention_type] = list(consistent)
    
    for attention_type in ['answer', 'confidence', 'analysis']:
        cats = consistent_categories[attention_type]
        print(f"{attention_type.title()}: {len(cats)} consistent categories: {cats}")

def save_detailed_results(category_counts, top_categories):
    """Save detailed results to CSV files for further analysis."""
    
    # Save category counts for each attention type and k
    detailed_results = []
    
    for attention_type in ['answer', 'confidence', 'analysis']:
        for k in range(1, 6):
            counts = category_counts[attention_type][k]
            total = sum(counts.values()) if counts.values() else 1
            
            for category, count in counts.items():
                detailed_results.append({
                    'attention_type': attention_type,
                    'k': k,
                    'category': category,
                    'count': count,
                    'frequency': count / total
                })
    
    df = pd.DataFrame(detailed_results)
    df.to_csv('/home/ubuntu/ray/confidinterp/data/category_attention_results.csv', index=False)
    
    print(f"\nDetailed results saved to category_attention_results.csv")

def main():
    """Main function to run the complete category attention analysis."""
    print("Loading categorized data...")
    categorized_data = load_categorized_data()
    print(f"Loaded {len(categorized_data)} categorized samples")
    
    print("Loading attention data...")
    attention_data = load_attention_data()
    print(f"Loaded {len(attention_data)} attention samples")
    
    print("Analyzing category attention patterns...")
    results = analyze_category_attention(categorized_data, attention_data)
    
    print("Counting category frequencies...")
    category_counts = count_category_frequencies(results)
    
    print("Identifying top categories...")
    top_categories = get_top_categories(category_counts)
    
    print("Creating visualizations...")
    create_category_plots(top_categories, category_counts)
    create_comparison_heatmap(category_counts)
    create_category_evolution_plot(category_counts)
    
    print("Generating summary...")
    print_category_summary(category_counts, top_categories)
    
    print("Saving detailed results...")
    save_detailed_results(category_counts, top_categories)
    
    print("\nAnalysis complete! Check the generated plots and summary statistics above.")

if __name__ == "__main__":
    main()