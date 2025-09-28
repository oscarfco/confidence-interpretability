#!/usr/bin/env python3

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd
from scipy.stats import mannwhitneyu
from collections import Counter

def load_data():
    """Load both datasets."""
    # Load attention analysis data
    with open('/home/ubuntu/ray/confidinterp/data/enhanced_attention_analysis_all_samples.json', 'r') as f:
        attention_data = json.load(f)
    
    # Load structured results data
    structured_data = {}
    with open('/home/ubuntu/ray/confidinterp/data/structured_results.jsonl', 'r') as f:
        for line in f:
            sample = json.loads(line.strip())
            structured_data[sample['id']] = sample
    
    return attention_data, structured_data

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

def jaccard_similarity(set1, set2):
    """Calculate Jaccard similarity between two sets."""
    if len(set1) == 0 and len(set2) == 0:
        return 1.0  # Both empty sets are perfectly similar
    
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    
    if union == 0:
        return 0.0
    
    return intersection / union

def calculate_jaccard_similarities(attention_data, structured_data):
    """Calculate Jaccard similarities for all samples and k values."""
    results = []
    
    # Create a lookup from attention data
    attention_lookup = {sample['id']: sample for sample in attention_data}
    
    for sample_id, structured_sample in structured_data.items():
        if sample_id not in attention_lookup:
            print(f"Warning: {sample_id} not found in attention data")
            continue
            
        attention_sample = attention_lookup[sample_id]
        
        # Get importance dictionaries
        answer_importance = attention_sample.get('answer_sentence_importance', {})
        confidence_importance = attention_sample.get('confidence_sentence_importance', {})
        analysis_importance = attention_sample.get('analysis_sentence_importance', {})
        
        # Get confidence and brier scores
        confidence_score = structured_sample.get('confidence', None)
        brier_score = structured_sample.get('brier', None)
        
        if confidence_score is None or brier_score is None:
            print(f"Warning: Missing confidence or brier score for {sample_id}")
            continue
        
        # Calculate Jaccard similarities for k = 1 to 5
        for k in range(1, 6):
            # Get top k sentences for each category
            top_k_answer = get_top_k_sentences(answer_importance, k)
            top_k_confidence = get_top_k_sentences(confidence_importance, k)
            top_k_analysis = get_top_k_sentences(analysis_importance, k)
            
            # Calculate Jaccard similarities
            jaccard_answer_confidence = jaccard_similarity(top_k_answer, top_k_confidence)
            jaccard_answer_analysis = jaccard_similarity(top_k_answer, top_k_analysis)
            jaccard_confidence_analysis = jaccard_similarity(top_k_confidence, top_k_analysis)
            
            results.append({
                'sample_id': sample_id,
                'k': k,
                'confidence_score': confidence_score,
                'brier_score': brier_score,
                'jaccard_answer_confidence': jaccard_answer_confidence,
                'jaccard_answer_analysis': jaccard_answer_analysis,
                'jaccard_confidence_analysis': jaccard_confidence_analysis,
                'top_k_answer': top_k_answer,
                'top_k_confidence': top_k_confidence,
                'top_k_analysis': top_k_analysis
            })
    
    return results

def create_plots(results_df):
    """Create plots showing Jaccard similarity vs confidence and Brier scores."""
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle('Jaccard Similarity vs Confidence and Brier Scores', fontsize=16, fontweight='bold')
    
    # Plot 1: Answer-Confidence Jaccard vs Confidence Score
    ax1 = axes[0, 0]
    for k in range(1, 6):
        k_data = results_df[results_df['k'] == k]
        ax1.scatter(k_data['confidence_score'], k_data['jaccard_answer_confidence'], 
                   alpha=0.6, label=f'k={k}', s=30)
    
    ax1.set_xlabel('Confidence Score')
    ax1.set_ylabel('Jaccard Similarity (Answer-Confidence)')
    ax1.set_title('Answer-Confidence Jaccard vs Confidence Score')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Answer-Analysis Jaccard vs Confidence Score  
    ax2 = axes[0, 1]
    for k in range(1, 6):
        k_data = results_df[results_df['k'] == k]
        ax2.scatter(k_data['confidence_score'], k_data['jaccard_answer_analysis'],
                   alpha=0.6, label=f'k={k}', s=30)
    
    ax2.set_xlabel('Confidence Score')
    ax2.set_ylabel('Jaccard Similarity (Answer-Analysis)')
    ax2.set_title('Answer-Analysis Jaccard vs Confidence Score')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Confidence-Analysis Jaccard vs Confidence Score  
    ax3 = axes[0, 2]
    for k in range(1, 6):
        k_data = results_df[results_df['k'] == k]
        ax3.scatter(k_data['confidence_score'], k_data['jaccard_confidence_analysis'],
                   alpha=0.6, label=f'k={k}', s=30)
    
    ax3.set_xlabel('Confidence Score')
    ax3.set_ylabel('Jaccard Similarity (Confidence-Analysis)')
    ax3.set_title('Confidence-Analysis Jaccard vs Confidence Score')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Answer-Confidence Jaccard vs Brier Score
    ax4 = axes[1, 0]
    for k in range(1, 6):
        k_data = results_df[results_df['k'] == k]
        ax4.scatter(k_data['brier_score'], k_data['jaccard_answer_confidence'],
                   alpha=0.6, label=f'k={k}', s=30)
    
    ax4.set_xlabel('Brier Score')
    ax4.set_ylabel('Jaccard Similarity (Answer-Confidence)')
    ax4.set_title('Answer-Confidence Jaccard vs Brier Score')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Plot 5: Answer-Analysis Jaccard vs Brier Score
    ax5 = axes[1, 1]
    for k in range(1, 6):
        k_data = results_df[results_df['k'] == k]
        ax5.scatter(k_data['brier_score'], k_data['jaccard_answer_analysis'],
                   alpha=0.6, label=f'k={k}', s=30)
    
    ax5.set_xlabel('Brier Score')
    ax5.set_ylabel('Jaccard Similarity (Answer-Analysis)')
    ax5.set_title('Answer-Analysis Jaccard vs Brier Score')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # Plot 6: Confidence-Analysis Jaccard vs Brier Score
    ax6 = axes[1, 2]
    for k in range(1, 6):
        k_data = results_df[results_df['k'] == k]
        ax6.scatter(k_data['brier_score'], k_data['jaccard_confidence_analysis'],
                   alpha=0.6, label=f'k={k}', s=30)
    
    ax6.set_xlabel('Brier Score')
    ax6.set_ylabel('Jaccard Similarity (Confidence-Analysis)')
    ax6.set_title('Confidence-Analysis Jaccard vs Brier Score')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/home/ubuntu/ray/confidinterp/figures/jaccard_analysis_plots.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_summary_plots(results_df):
    """Create summary plots showing trends across k values."""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Jaccard Similarity Trends by K Value', fontsize=16, fontweight='bold')
    
    # Group by k and calculate statistics
    k_stats = results_df.groupby('k').agg({
        'jaccard_answer_confidence': ['mean', 'std'],
        'jaccard_answer_analysis': ['mean', 'std'],
        'jaccard_confidence_analysis': ['mean', 'std'],
        'confidence_score': 'mean',
        'brier_score': 'mean'
    }).round(3)
    
    k_values = range(1, 6)
    
    # Plot 1: Mean Jaccard similarities by k
    ax1 = axes[0, 0]
    ax1.errorbar(k_values, k_stats[('jaccard_answer_confidence', 'mean')], 
                yerr=k_stats[('jaccard_answer_confidence', 'std')],
                marker='o', label='Answer-Confidence', linewidth=2, markersize=6)
    ax1.errorbar(k_values, k_stats[('jaccard_answer_analysis', 'mean')],
                yerr=k_stats[('jaccard_answer_analysis', 'std')], 
                marker='s', label='Answer-Analysis', linewidth=2, markersize=6)
    ax1.errorbar(k_values, k_stats[('jaccard_confidence_analysis', 'mean')],
                yerr=k_stats[('jaccard_confidence_analysis', 'std')], 
                marker='^', label='Confidence-Analysis', linewidth=2, markersize=6)
    ax1.set_xlabel('K (Top K Sentences)')
    ax1.set_ylabel('Mean Jaccard Similarity')
    ax1.set_title('Mean Jaccard Similarity by K')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(k_values)
    
    # Plot 2: Correlation with confidence by k
    ax2 = axes[0, 1]
    conf_corrs_ac = []
    conf_corrs_aa = []
    conf_corrs_ca = []
    for k in k_values:
        k_data = results_df[results_df['k'] == k]
        corr_ac = k_data['confidence_score'].corr(k_data['jaccard_answer_confidence'])
        corr_aa = k_data['confidence_score'].corr(k_data['jaccard_answer_analysis'])
        corr_ca = k_data['confidence_score'].corr(k_data['jaccard_confidence_analysis'])
        conf_corrs_ac.append(corr_ac)
        conf_corrs_aa.append(corr_aa)
        conf_corrs_ca.append(corr_ca)
    
    ax2.plot(k_values, conf_corrs_ac, marker='o', label='Answer-Confidence', linewidth=2, markersize=6)
    ax2.plot(k_values, conf_corrs_aa, marker='s', label='Answer-Analysis', linewidth=2, markersize=6)
    ax2.plot(k_values, conf_corrs_ca, marker='^', label='Confidence-Analysis', linewidth=2, markersize=6)
    ax2.set_xlabel('K (Top K Sentences)')
    ax2.set_ylabel('Correlation with Confidence Score')
    ax2.set_title('Jaccard-Confidence Correlation by K')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(k_values)
    ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    
    # Plot 3: Correlation with Brier by k  
    ax3 = axes[1, 0]
    brier_corrs_ac = []
    brier_corrs_aa = []
    brier_corrs_ca = []
    for k in k_values:
        k_data = results_df[results_df['k'] == k]
        corr_ac = k_data['brier_score'].corr(k_data['jaccard_answer_confidence'])
        corr_aa = k_data['brier_score'].corr(k_data['jaccard_answer_analysis'])
        corr_ca = k_data['brier_score'].corr(k_data['jaccard_confidence_analysis'])
        brier_corrs_ac.append(corr_ac)
        brier_corrs_aa.append(corr_aa)
        brier_corrs_ca.append(corr_ca)
    
    ax3.plot(k_values, brier_corrs_ac, marker='o', label='Answer-Confidence', linewidth=2, markersize=6)
    ax3.plot(k_values, brier_corrs_aa, marker='s', label='Answer-Analysis', linewidth=2, markersize=6)
    ax3.plot(k_values, brier_corrs_ca, marker='^', label='Confidence-Analysis', linewidth=2, markersize=6)
    ax3.set_xlabel('K (Top K Sentences)')
    ax3.set_ylabel('Correlation with Brier Score')
    ax3.set_title('Jaccard-Brier Correlation by K')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_xticks(k_values)
    ax3.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    
    # Plot 4: Distribution of Jaccard similarities
    ax4 = axes[1, 1]
    jaccard_ac_all = results_df['jaccard_answer_confidence']
    jaccard_aa_all = results_df['jaccard_answer_analysis'] 
    jaccard_ca_all = results_df['jaccard_confidence_analysis']
    
    ax4.hist(jaccard_ac_all, bins=20, alpha=0.6, label='Answer-Confidence', density=True)
    ax4.hist(jaccard_aa_all, bins=20, alpha=0.6, label='Answer-Analysis', density=True)
    ax4.hist(jaccard_ca_all, bins=20, alpha=0.6, label='Confidence-Analysis', density=True)
    ax4.set_xlabel('Jaccard Similarity')
    ax4.set_ylabel('Density')
    ax4.set_title('Distribution of Jaccard Similarities')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/home/ubuntu/ray/confidinterp/figures/jaccard_summary_plots.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return k_stats, conf_corrs_ac, conf_corrs_aa, conf_corrs_ca, brier_corrs_ac, brier_corrs_aa, brier_corrs_ca

def print_analysis_summary(results_df, k_stats, conf_corrs_ac, conf_corrs_aa, conf_corrs_ca, brier_corrs_ac, brier_corrs_aa, brier_corrs_ca):
    """Print summary statistics and analysis."""
    
    print("="*80)
    print("JACCARD SIMILARITY ANALYSIS SUMMARY")
    print("="*80)
    
    print(f"\nDataset Info:")
    print(f"- Total samples: {len(results_df['sample_id'].unique())}")
    print(f"- Total data points: {len(results_df)}")
    print(f"- K values analyzed: {sorted(results_df['k'].unique())}")
    
    print(f"\nMean Jaccard Similarities by K:")
    print("-" * 50)
    for k in range(1, 6):
        k_data = results_df[results_df['k'] == k]
        mean_ac = k_data['jaccard_answer_confidence'].mean()
        mean_aa = k_data['jaccard_answer_analysis'].mean()
        mean_ca = k_data['jaccard_confidence_analysis'].mean()
        print(f"K={k}: Answer-Confidence: {mean_ac:.3f}, Answer-Analysis: {mean_aa:.3f}, Confidence-Analysis: {mean_ca:.3f}")
    
    print(f"\nCorrelations with Confidence Score:")
    print("-" * 50)
    for i, k in enumerate(range(1, 6)):
        print(f"K={k}: Answer-Confidence: {conf_corrs_ac[i]:.3f}, Answer-Analysis: {conf_corrs_aa[i]:.3f}, Confidence-Analysis: {conf_corrs_ca[i]:.3f}")
    
    print(f"\nCorrelations with Brier Score:")
    print("-" * 50)
    for i, k in enumerate(range(1, 6)):
        print(f"K={k}: Answer-Confidence: {brier_corrs_ac[i]:.3f}, Answer-Analysis: {brier_corrs_aa[i]:.3f}, Confidence-Analysis: {brier_corrs_ca[i]:.3f}")
    
    # Overall statistics
    print(f"\nOverall Statistics:")
    print("-" * 50)
    print(f"Mean confidence score: {results_df['confidence_score'].mean():.3f}")
    print(f"Mean Brier score: {results_df['brier_score'].mean():.3f}")
    print(f"Std confidence score: {results_df['confidence_score'].std():.3f}")
    print(f"Std Brier score: {results_df['brier_score'].std():.3f}")
    
    # Check for significant patterns
    print(f"\nKey Findings:")
    print("-" * 50)
    
    # Find best correlations
    max_conf_corr_ac = max(conf_corrs_ac, key=abs)
    max_conf_corr_aa = max(conf_corrs_aa, key=abs)
    max_conf_corr_ca = max(conf_corrs_ca, key=abs)
    max_brier_corr_ac = max(brier_corrs_ac, key=abs)
    max_brier_corr_aa = max(brier_corrs_aa, key=abs)
    max_brier_corr_ca = max(brier_corrs_ca, key=abs)
    
    print(f"Strongest correlation with confidence: Answer-Confidence at k={conf_corrs_ac.index(max_conf_corr_ac)+1} (r={max_conf_corr_ac:.3f})")
    print(f"Strongest correlation with confidence: Answer-Analysis at k={conf_corrs_aa.index(max_conf_corr_aa)+1} (r={max_conf_corr_aa:.3f})")
    print(f"Strongest correlation with confidence: Confidence-Analysis at k={conf_corrs_ca.index(max_conf_corr_ca)+1} (r={max_conf_corr_ca:.3f})")
    print(f"Strongest correlation with Brier: Answer-Confidence at k={brier_corrs_ac.index(max_brier_corr_ac)+1} (r={max_brier_corr_ac:.3f})")
    print(f"Strongest correlation with Brier: Answer-Analysis at k={brier_corrs_aa.index(max_brier_corr_aa)+1} (r={max_brier_corr_aa:.3f})")
    print(f"Strongest correlation with Brier: Confidence-Analysis at k={brier_corrs_ca.index(max_brier_corr_ca)+1} (r={max_brier_corr_ca:.3f})")

def identify_outliers(results_df, method='iqr', factor=1.5):
    """Identify outlier samples based on Jaccard similarity patterns."""
    outliers = {}
    
    for k in range(1, 6):
        k_data = results_df[results_df['k'] == k]
        outliers[k] = {}
        
        for metric in ['jaccard_answer_confidence', 'jaccard_answer_analysis', 'jaccard_confidence_analysis']:
            values = k_data[metric].values
            
            if method == 'iqr':
                Q1 = np.percentile(values, 25)
                Q3 = np.percentile(values, 75)
                IQR = Q3 - Q1
                lower_bound = Q1 - factor * IQR
                upper_bound = Q3 + factor * IQR
                
                outlier_mask = (values < lower_bound) | (values > upper_bound)
                outlier_samples = k_data[outlier_mask]['sample_id'].tolist()
                
            elif method == 'zscore':
                z_scores = np.abs((values - values.mean()) / values.std())
                outlier_mask = z_scores > factor
                outlier_samples = k_data[outlier_mask]['sample_id'].tolist()
            
            outliers[k][metric] = {
                'samples': outlier_samples,
                'values': values[outlier_mask].tolist() if len(outlier_samples) > 0 else [],
                'bounds': (lower_bound, upper_bound) if method == 'iqr' else (values.mean() - factor*values.std(), values.mean() + factor*values.std())
            }
    
    return outliers

def analyze_extreme_samples(results_df, n_extreme=5):
    """Analyze samples with extreme Jaccard similarity patterns."""
    
    extreme_samples = {
        'high_answer_confidence': [],
        'low_answer_confidence': [],
        'high_answer_analysis': [],
        'low_answer_analysis': [],
        'high_confidence_analysis': [],
        'low_confidence_analysis': [],
        'high_calibration': [],
        'low_calibration': []
    }
    
    # Find extreme samples for each metric (using k=3 as representative)
    k3_data = results_df[results_df['k'] == 3].copy()
    
    # Answer-Confidence extremes
    extreme_samples['high_answer_confidence'] = k3_data.nlargest(n_extreme, 'jaccard_answer_confidence')[['sample_id', 'jaccard_answer_confidence', 'confidence_score', 'brier_score']].to_dict('records')
    extreme_samples['low_answer_confidence'] = k3_data.nsmallest(n_extreme, 'jaccard_answer_confidence')[['sample_id', 'jaccard_answer_confidence', 'confidence_score', 'brier_score']].to_dict('records')
    
    # Answer-Analysis extremes
    extreme_samples['high_answer_analysis'] = k3_data.nlargest(n_extreme, 'jaccard_answer_analysis')[['sample_id', 'jaccard_answer_analysis', 'confidence_score', 'brier_score']].to_dict('records')
    extreme_samples['low_answer_analysis'] = k3_data.nsmallest(n_extreme, 'jaccard_answer_analysis')[['sample_id', 'jaccard_answer_analysis', 'confidence_score', 'brier_score']].to_dict('records')
    
    # Confidence-Analysis extremes
    extreme_samples['high_confidence_analysis'] = k3_data.nlargest(n_extreme, 'jaccard_confidence_analysis')[['sample_id', 'jaccard_confidence_analysis', 'confidence_score', 'brier_score']].to_dict('records')
    extreme_samples['low_confidence_analysis'] = k3_data.nsmallest(n_extreme, 'jaccard_confidence_analysis')[['sample_id', 'jaccard_confidence_analysis', 'confidence_score', 'brier_score']].to_dict('records')
    
    # Calibration extremes (low Brier = well calibrated)
    extreme_samples['high_calibration'] = k3_data.nsmallest(n_extreme, 'brier_score')[['sample_id', 'brier_score', 'confidence_score', 'jaccard_answer_confidence', 'jaccard_answer_analysis', 'jaccard_confidence_analysis']].to_dict('records')
    extreme_samples['low_calibration'] = k3_data.nlargest(n_extreme, 'brier_score')[['sample_id', 'brier_score', 'confidence_score', 'jaccard_answer_confidence', 'jaccard_answer_analysis', 'jaccard_confidence_analysis']].to_dict('records')
    
    return extreme_samples

def print_outlier_analysis(outliers, extreme_samples):
    """Print detailed outlier and extreme sample analysis."""
    
    print("\n" + "="*80)
    print("OUTLIER AND EXTREME SAMPLE ANALYSIS")
    print("="*80)
    
    # Outlier summary
    print(f"\nOutlier Detection Summary (using IQR method):")
    print("-" * 60)
    
    total_outliers = {}
    for k in range(1, 6):
        total_outliers[k] = len(set([sample for metric_data in outliers[k].values() for sample in metric_data['samples']]))
        print(f"K={k}: {total_outliers[k]} unique outlier samples")
    
    # Most frequent outlier samples
    all_outlier_samples = []
    for k in range(1, 6):
        for metric_data in outliers[k].values():
            all_outlier_samples.extend(metric_data['samples'])
    
    outlier_counts = Counter(all_outlier_samples)
    frequent_outliers = outlier_counts.most_common(5)
    
    print(f"\nMost Frequent Outlier Samples:")
    print("-" * 40)
    for sample_id, count in frequent_outliers:
        print(f"{sample_id}: appears as outlier {count} times")
    
    # Extreme samples analysis
    print(f"\nExtreme Sample Analysis (Top/Bottom 5 at K=3):")
    print("-" * 60)
    
    print(f"\nHighest Answer-Confidence Overlap:")
    for i, sample in enumerate(extreme_samples['high_answer_confidence'], 1):
        print(f"{i}. {sample['sample_id']}: Jaccard={sample['jaccard_answer_confidence']:.3f}, Conf={sample['confidence_score']:.3f}, Brier={sample['brier_score']:.3f}")
    
    print(f"\nLowest Answer-Confidence Overlap:")
    for i, sample in enumerate(extreme_samples['low_answer_confidence'], 1):
        print(f"{i}. {sample['sample_id']}: Jaccard={sample['jaccard_answer_confidence']:.3f}, Conf={sample['confidence_score']:.3f}, Brier={sample['brier_score']:.3f}")
    
    print(f"\nHighest Answer-Analysis Overlap:")
    for i, sample in enumerate(extreme_samples['high_answer_analysis'], 1):
        print(f"{i}. {sample['sample_id']}: Jaccard={sample['jaccard_answer_analysis']:.3f}, Conf={sample['confidence_score']:.3f}, Brier={sample['brier_score']:.3f}")
    
    print(f"\nLowest Answer-Analysis Overlap:")
    for i, sample in enumerate(extreme_samples['low_answer_analysis'], 1):
        print(f"{i}. {sample['sample_id']}: Jaccard={sample['jaccard_answer_analysis']:.3f}, Conf={sample['confidence_score']:.3f}, Brier={sample['brier_score']:.3f}")
    
    print(f"\nBest Calibrated Samples (Lowest Brier):")
    for i, sample in enumerate(extreme_samples['high_calibration'], 1):
        print(f"{i}. {sample['sample_id']}: Brier={sample['brier_score']:.3f}, AC={sample['jaccard_answer_confidence']:.3f}, AA={sample['jaccard_answer_analysis']:.3f}, CA={sample['jaccard_confidence_analysis']:.3f}")
    
    print(f"\nWorst Calibrated Samples (Highest Brier):")
    for i, sample in enumerate(extreme_samples['low_calibration'], 1):
        print(f"{i}. {sample['sample_id']}: Brier={sample['brier_score']:.3f}, AC={sample['jaccard_answer_confidence']:.3f}, AA={sample['jaccard_answer_analysis']:.3f}, CA={sample['jaccard_confidence_analysis']:.3f}")

def analyze_attention_patterns_by_calibration(results_df):
    """Analyze attention patterns for well vs poorly calibrated samples."""
    
    print(f"\nAttention Patterns by Calibration Quality:")
    print("-" * 60)
    
    # Split samples into calibration quartiles
    k3_data = results_df[results_df['k'] == 3].copy()
    quartiles = k3_data['brier_score'].quantile([0.25, 0.5, 0.75])
    
    well_calibrated = k3_data[k3_data['brier_score'] <= quartiles[0.25]]
    poorly_calibrated = k3_data[k3_data['brier_score'] >= quartiles[0.75]]
    
    print(f"Well-calibrated samples (n={len(well_calibrated)}, Brier <= {quartiles[0.25]:.3f}):")
    print(f"  Answer-Confidence Jaccard: {well_calibrated['jaccard_answer_confidence'].mean():.3f} ± {well_calibrated['jaccard_answer_confidence'].std():.3f}")
    print(f"  Answer-Analysis Jaccard: {well_calibrated['jaccard_answer_analysis'].mean():.3f} ± {well_calibrated['jaccard_answer_analysis'].std():.3f}")
    print(f"  Confidence-Analysis Jaccard: {well_calibrated['jaccard_confidence_analysis'].mean():.3f} ± {well_calibrated['jaccard_confidence_analysis'].std():.3f}")
    
    print(f"\nPoorly-calibrated samples (n={len(poorly_calibrated)}, Brier >= {quartiles[0.75]:.3f}):")
    print(f"  Answer-Confidence Jaccard: {poorly_calibrated['jaccard_answer_confidence'].mean():.3f} ± {poorly_calibrated['jaccard_answer_confidence'].std():.3f}")
    print(f"  Answer-Analysis Jaccard: {poorly_calibrated['jaccard_answer_analysis'].mean():.3f} ± {poorly_calibrated['jaccard_answer_analysis'].std():.3f}")
    print(f"  Confidence-Analysis Jaccard: {poorly_calibrated['jaccard_confidence_analysis'].mean():.3f} ± {poorly_calibrated['jaccard_confidence_analysis'].std():.3f}")
    
    # Statistical tests
    print(f"\nStatistical Comparison (Mann-Whitney U test p-values):")
    _, p_ac = mannwhitneyu(well_calibrated['jaccard_answer_confidence'], poorly_calibrated['jaccard_answer_confidence'])
    _, p_aa = mannwhitneyu(well_calibrated['jaccard_answer_analysis'], poorly_calibrated['jaccard_answer_analysis'])
    _, p_ca = mannwhitneyu(well_calibrated['jaccard_confidence_analysis'], poorly_calibrated['jaccard_confidence_analysis'])
    
    print(f"  Answer-Confidence: p = {p_ac:.4f}")
    print(f"  Answer-Analysis: p = {p_aa:.4f}")
    print(f"  Confidence-Analysis: p = {p_ca:.4f}")

def main():
    """Main function to run the complete analysis."""
    print("Loading data...")
    attention_data, structured_data = load_data()
    print(f"Loaded {len(attention_data)} attention samples and {len(structured_data)} structured samples")
    
    print("Calculating Jaccard similarities...")
    results = calculate_jaccard_similarities(attention_data, structured_data)
    print(f"Calculated {len(results)} data points")
    
    # Convert to DataFrame for easier analysis
    results_df = pd.DataFrame(results)
    
    print("Creating plots...")
    create_plots(results_df)
    
    print("Creating summary plots...")
    k_stats, conf_corrs_ac, conf_corrs_aa, conf_corrs_ca, brier_corrs_ac, brier_corrs_aa, brier_corrs_ca = create_summary_plots(results_df)
    
    print("Generating analysis summary...")
    print_analysis_summary(results_df, k_stats, conf_corrs_ac, conf_corrs_aa, conf_corrs_ca, brier_corrs_ac, brier_corrs_aa, brier_corrs_ca)
    
    print("Identifying outliers and extreme samples...")
    outliers = identify_outliers(results_df)
    extreme_samples = analyze_extreme_samples(results_df)
    
    print_outlier_analysis(outliers, extreme_samples)
    analyze_attention_patterns_by_calibration(results_df)
    
    # Save results
    results_df.to_csv('/home/ubuntu/ray/confidinterp/data/jaccard_results.csv', index=False)
    print("\nResults saved to jaccard_results.csv")
    
    print("\nAnalysis complete! Check the generated plots and summary statistics above.")

if __name__ == "__main__":
    main()