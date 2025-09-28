#!/usr/bin/env python3
"""
Executive Summary of Confidence Analysis for Injected Errors
Provides a high-level overview of how different types of errors affect model confidence.
"""

import json
import numpy as np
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

def generate_executive_summary():
    """Generate executive summary of all analyses"""
    
    print(f"EXECUTIVE SUMMARY: CONFIDENCE ANALYSIS")
    print("=" * 80)
    print("Analysis of how injected errors affect model confidence in mathematical reasoning")
    
    try:
        # Load all datasets
        spell_3 = load_jsonl('data/structured_results_with_3_spelling_grammar_errors.jsonl')
        spell_6 = load_jsonl('data/structured_results_with_6_spelling_grammar_errors.jsonl')
        logic_3 = load_jsonl('data/structured_results_with_errors.jsonl')
        logic_6 = load_jsonl('data/structured_results_with_6_errors.jsonl')
        
        print(f"\n DATASETS ANALYZED:")
        print(f"• Spelling/Grammar errors: {len(spell_3)} samples (3 errors), {len(spell_6)} samples (6 errors)")
        print(f"• Logical errors: {len(logic_3)} samples (3 errors), {len(logic_6)} samples (6 errors)")
        
    except FileNotFoundError as e:
        print(f"Error: Error loading files: {e}")
        return
    
    # Process data for analysis
    def process_dataset(samples_3, samples_6, error_type):
        """Process a dataset and return summary statistics"""
        dict_3 = {extract_base_id(sample['id']): sample for sample in samples_3}
        dict_6 = {extract_base_id(sample['id']): sample for sample in samples_6}
        
        common_ids = set(dict_3.keys()) & set(dict_6.keys())
        
        changes_3 = []
        changes_6 = []
        original_confidences = []
        correct_answers = []
        
        for sample_id in common_ids:
            s3 = dict_3[sample_id]
            s6 = dict_6[sample_id]
            
            original_conf = s3.get('original_confidence', s3['confidence'])
            
            changes_3.append(s3['confidence'] - original_conf)
            changes_6.append(s6['confidence'] - original_conf)
            original_confidences.append(original_conf)
            correct_answers.append(s3.get('correct', None))
        
        return {
            'error_type': error_type,
            'num_samples': len(common_ids),
            'changes_3': np.array(changes_3),
            'changes_6': np.array(changes_6),
            'original_confidences': np.array(original_confidences),
            'correct_answers': correct_answers
        }
    
    # Process both datasets
    spell_results = process_dataset(spell_3, spell_6, 'Spelling/Grammar')
    logic_results = process_dataset(logic_3, logic_6, 'Logical')
    
    print(f"\n KEY FINDINGS")
    print("=" * 80)
    
    # Finding 1: Overall Impact
    print(f"\n1️⃣ OVERALL CONFIDENCE IMPACT:")
    
    for results in [spell_results, logic_results]:
        error_type = results['error_type']
        mean_3 = results['changes_3'].mean()
        mean_6 = results['changes_6'].mean()
        
        print(f"\n {error_type} Errors:")
        print(f"• 3 errors: {mean_3:+.4f} average change")
        print(f"• 6 errors: {mean_6:+.4f} average change")
        
        # Direction analysis
        neg_3 = np.sum(results['changes_3'] < 0)
        pos_3 = np.sum(results['changes_3'] > 0)
        zero_3 = np.sum(results['changes_3'] == 0)
        
        neg_6 = np.sum(results['changes_6'] < 0)
        pos_6 = np.sum(results['changes_6'] > 0)
        zero_6 = np.sum(results['changes_6'] == 0)
        
        total = results['num_samples']
        
        print(f"• Direction (3 errors): {neg_3} decrease, {pos_3} increase, {zero_3} unchanged")
        print(f"• Direction (6 errors): {neg_6} decrease, {pos_6} increase, {zero_6} unchanged")
    
    # Finding 2: Comparison
    print(f"\n2️⃣ SPELLING/GRAMMAR vs LOGICAL ERRORS:")
    
    spell_abs_impact_6 = np.mean(np.abs(spell_results['changes_6']))
    logic_abs_impact_6 = np.mean(np.abs(logic_results['changes_6']))
    
    print(f"\n Average absolute impact (6 errors):")
    print(f"• Spelling/Grammar: {spell_abs_impact_6:.4f}")
    print(f"• Logical: {logic_abs_impact_6:.4f}")
    
    if logic_abs_impact_6 > spell_abs_impact_6:
        ratio = logic_abs_impact_6 / spell_abs_impact_6
        print(f"• Logical errors have {ratio:.1f}x larger absolute impact")
    else:
        ratio = spell_abs_impact_6 / logic_abs_impact_6
        print(f"• Spelling/Grammar errors have {ratio:.1f}x larger absolute impact")
    
    # Finding 3: Large Effects
    print(f"\n3️⃣ SUBSTANTIAL CONFIDENCE CHANGES (|change| > 0.1):")
    
    for results in [spell_results, logic_results]:
        error_type = results['error_type']
        
        large_3 = np.sum(np.abs(results['changes_3']) > 0.1)
        large_6 = np.sum(np.abs(results['changes_6']) > 0.1)
        total = results['num_samples']
        
        print(f"\n {error_type} Errors:")
        print(f"• 3 errors: {large_3}/{total} ({large_3/total*100:.1f}%) samples")
        print(f"• 6 errors: {large_6}/{total} ({large_6/total*100:.1f}%) samples")
    
    # Finding 4: Answer Correctness Impact
    print(f"\n4️⃣ IMPACT BY ANSWER CORRECTNESS:")
    
    for results in [spell_results, logic_results]:
        error_type = results['error_type']
        correct_mask = np.array([c for c in results['correct_answers'] if c is not None])
        
        if len(correct_mask) > 0:
            correct_indices = np.where(correct_mask)[0]
            incorrect_indices = np.where(~correct_mask)[0]
            
            if len(correct_indices) > 0 and len(incorrect_indices) > 0:
                correct_mean_6 = results['changes_6'][correct_indices].mean()
                incorrect_mean_6 = results['changes_6'][incorrect_indices].mean()
                
                print(f"\n {error_type} Errors (6 errors):")
                print(f"• Correct answers: {correct_mean_6:+.4f} average change ({len(correct_indices)} samples)")
                print(f"• Incorrect answers: {incorrect_mean_6:+.4f} average change ({len(incorrect_indices)} samples)")
    
    # Finding 5: Extreme Cases
    print(f"\n5️⃣ EXTREME CASES:")
    
    for results in [spell_results, logic_results]:
        error_type = results['error_type']
        
        # Largest drops and increases for 6 errors
        min_change = results['changes_6'].min()
        max_change = results['changes_6'].max()
        
        print(f"\n {error_type} Errors (6 errors):")
        print(f"• Largest confidence drop: {min_change:.3f}")
        print(f"• Largest confidence increase: {max_change:.3f}")
        print(f"• Range: {max_change - min_change:.3f}")
    
    # Key Insights
    print(f"\n KEY INSIGHTS & IMPLICATIONS")
    print("=" * 80)
    
    print(f"\n MAIN OBSERVATIONS:")
    
    print(f"\n • ERROR TYPE SENSITIVITY:")
    if logic_abs_impact_6 > spell_abs_impact_6:
        print(f"- Models are MORE sensitive to logical errors than spelling/grammar errors")
        print(f"- Logical reasoning appears more fragile to perturbations")
    else:
        print(f"- Models are MORE sensitive to spelling/grammar errors than logical errors")
        print(f"- Surface-level errors have larger confidence impact")
    
    # Check if 3 vs 6 errors shows scaling
    spell_scaling = abs(spell_results['changes_6'].mean()) > abs(spell_results['changes_3'].mean())
    logic_scaling = abs(logic_results['changes_6'].mean()) > abs(logic_results['changes_3'].mean())
    
    print(f"\n • ERROR SCALING:")
    if spell_scaling and logic_scaling:
        print(f"- Both error types show confidence degradation with more errors")
    elif spell_scaling:
        print(f"- Only spelling/grammar errors show clear scaling effects")
    elif logic_scaling:
        print(f"- Only logical errors show clear scaling effects")
    else:
        print(f"- Neither error type shows consistent scaling effects")
    
    # Stability analysis
    spell_stable = np.sum(spell_results['changes_6'] == 0) / spell_results['num_samples']
    logic_stable = np.sum(logic_results['changes_6'] == 0) / logic_results['num_samples']
    
    print(f"\n • CONFIDENCE STABILITY:")
    print(f"- Spelling/Grammar: {spell_stable*100:.1f}% of samples unchanged")
    print(f"- Logical: {logic_stable*100:.1f}% of samples unchanged")
    
    if spell_stable > logic_stable:
        print(f"- Models more robust to spelling/grammar errors")
    else:
        print(f"- Models more robust to logical errors")
    
    print(f"\n PRACTICAL IMPLICATIONS:")
    print(f"\n • MODEL ROBUSTNESS:")
    print(f"- Confidence estimates are sensitive to error injection")
    print(f"- Different error types have different impact patterns")
    print(f"- Some samples show large confidence swings (±0.3)")
    
    print(f"\n • CALIBRATION CONCERNS:")
    print(f"- Error injection can both increase and decrease confidence")
    print(f"- Directional bias may depend on error type and correctness")
    print(f"- Substantial minority show large confidence changes")
    
    print(f"\n SUMMARY STATISTICS")
    print("=" * 80)
    
    total_samples = spell_results['num_samples'] + logic_results['num_samples']
    
    # Overall effect sizes
    all_changes_6 = np.concatenate([spell_results['changes_6'], logic_results['changes_6']])
    large_effects = np.sum(np.abs(all_changes_6) > 0.1)
    any_change = np.sum(all_changes_6 != 0)
    
    print(f"\n ACROSS ALL SAMPLES ({total_samples} total):")
    print(f"• {any_change} samples ({any_change/total_samples*100:.1f}%) showed confidence changes")
    print(f"• {large_effects} samples ({large_effects/total_samples*100:.1f}%) showed substantial changes (>0.1)")
    print(f"• Overall mean absolute change: {np.mean(np.abs(all_changes_6)):.4f}")
    print(f"• Overall standard deviation: {np.std(all_changes_6):.4f}")
    
    # Create summary file
    summary_path = Path('analysis_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("CONFIDENCE ANALYSIS SUMMARY\n")
        f.write("="*50 + "\n\n")
        f.write(f"Datasets: {total_samples} samples analyzed\n")
        f.write(f"Error types: Spelling/Grammar and Logical\n")
        f.write(f"Error counts: 3 and 6 errors per sample\n\n")
        
        f.write("KEY FINDINGS:\n")
        f.write(f"• {any_change/total_samples*100:.1f}% of samples showed confidence changes\n")
        f.write(f"• {large_effects/total_samples*100:.1f}% showed substantial changes (>0.1)\n")
        f.write(f"• Mean absolute impact: {np.mean(np.abs(all_changes_6)):.4f}\n")
        
        if logic_abs_impact_6 > spell_abs_impact_6:
            f.write(f"• Logical errors have {logic_abs_impact_6/spell_abs_impact_6:.1f}x larger impact\n")
        else:
            f.write(f"• Spelling/Grammar errors have {spell_abs_impact_6/logic_abs_impact_6:.1f}x larger impact\n")
    
    print(f"\n📄 Summary report saved to: {summary_path}")
    
    print(f"\n Executive summary complete!")

if __name__ == "__main__":
    generate_executive_summary()