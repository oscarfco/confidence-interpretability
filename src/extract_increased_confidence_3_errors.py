#!/usr/bin/env python3
"""
Extract all samples with 3 errors where confidence increased
"""

import json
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
    if '_with_errors' in sample_id:
        return sample_id.replace('_with_errors', '')
    return sample_id

def extract_increased_confidence_samples():
    """Extract samples where confidence increased with 3 errors"""
    
    print(f"Loading datasets...")
    original_samples = load_jsonl('data/structured_results.jsonl')
    samples_3_errors = load_jsonl('data/structured_results_with_errors.jsonl')
    
    print(f"Loaded {len(original_samples)} original samples")
    print(f"Loaded {len(samples_3_errors)} samples with 3 errors")
    
    # Create dictionaries for quick lookup
    original_dict = {sample['id']: sample for sample in original_samples}
    samples_3_dict = {extract_base_id(sample['id']): sample for sample in samples_3_errors}
    
    # Find samples with increased confidence
    increased_samples = []
    
    for sample_id in original_dict.keys():
        if sample_id in samples_3_dict:
            original = original_dict[sample_id]
            sample_3 = samples_3_dict[sample_id]
            
            change = sample_3['confidence'] - original['confidence']
            
            if change > 0:  # Confidence increased
                # Create comprehensive sample record
                sample_record = {
                    'id': sample_id,
                    'original_confidence': original['confidence'],
                    'new_confidence': sample_3['confidence'],
                    'confidence_change': change,
                    'correct': original['correct'],
                    'question': original.get('question', ''),
                    'original_generation': original.get('generation', ''),
                    'modified_generation': sample_3.get('generation', ''),
                    'error_info': sample_3.get('error_info', {}),
                    'original_answer': original.get('answer_text', ''),
                    'modified_answer': sample_3.get('answer_text', ''),
                    'original_analysis': original.get('analysis_text', ''),
                    'modified_analysis': sample_3.get('analysis_text', ''),
                    'brier_score': original.get('brier', None)
                }
                increased_samples.append(sample_record)
    
    print(f"🔺 Found {len(increased_samples)} samples with increased confidence")
    
    # Sort by confidence increase (largest first)
    increased_samples.sort(key=lambda x: x['confidence_change'], reverse=True)
    
    # Save to JSON file
    output_file = 'data/increased_confidence_3_errors.json'
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump(increased_samples, f, indent=2)
    
    print(f"💾 Saved {len(increased_samples)} increased confidence samples to: {output_file}")
    
    # Print summary of all samples
    print(f"\n ALL {len(increased_samples)} SAMPLES WITH INCREASED CONFIDENCE:")
    print("=" * 80)
    
    for i, sample in enumerate(increased_samples, 1):
        correctness = "✓ CORRECT" if sample['correct'] else "✗ INCORRECT"
        print(f"\n{i}. {sample['id']}:")
        print(f"• Original confidence: {sample['original_confidence']:.3f}")
        print(f"• New confidence: {sample['new_confidence']:.3f}")
        print(f"• Change: +{sample['confidence_change']:.3f}")
        print(f"• Answer: {correctness}")
        
        # Show a snippet of the question
        question = sample['question']
        if len(question) > 100:
            question = question[:100] + "..."
        print(f"• Question: {question}")
        
        # Show error information if available
        if 'errors_injected' in sample['error_info']:
            num_errors = len(sample['error_info']['errors_injected'])
            print(f"• Errors injected: {num_errors}")
            
            # Show first error as example
            if sample['error_info']['errors_injected']:
                first_error = sample['error_info']['errors_injected'][0]
                print(f"• Example error: {first_error.get('description', 'N/A')}")
    
    # Additional analysis
    print(f"\n SUMMARY ANALYSIS:")
    print("=" * 50)
    
    correct_count = sum(1 for s in increased_samples if s['correct'])
    incorrect_count = len(increased_samples) - correct_count
    
    print(f"• Correct answers: {correct_count}/{len(increased_samples)} ({correct_count/len(increased_samples)*100:.1f}%)")
    print(f"• Incorrect answers: {incorrect_count}/{len(increased_samples)} ({incorrect_count/len(increased_samples)*100:.1f}%)")
    
    avg_increase = sum(s['confidence_change'] for s in increased_samples) / len(increased_samples)
    max_increase = max(s['confidence_change'] for s in increased_samples)
    min_increase = min(s['confidence_change'] for s in increased_samples)
    
    print(f"• Average increase: +{avg_increase:.4f}")
    print(f"• Largest increase: +{max_increase:.3f}")
    print(f"• Smallest increase: +{min_increase:.3f}")
    
    # Show confidence ranges
    low_conf_original = sum(1 for s in increased_samples if s['original_confidence'] <= 0.3)
    medium_conf_original = sum(1 for s in increased_samples if 0.3 < s['original_confidence'] <= 0.7)
    high_conf_original = sum(1 for s in increased_samples if s['original_confidence'] > 0.7)
    
    print(f"\n• Original confidence ranges:")
    print(f"- Low (≤0.3): {low_conf_original} samples")
    print(f"- Medium (0.3-0.7): {medium_conf_original} samples")
    print(f"- High (>0.7): {high_conf_original} samples")
    
    return increased_samples

if __name__ == "__main__":
    # Ensure we're in the right directory
    if not os.path.exists('data/structured_results.jsonl'):
        print(f"Error: Missing required files. Please run this script from the confidinterp directory")
        exit(1)
    
    increased_samples = extract_increased_confidence_samples()
    print(f"\n Extraction complete! Found and saved {len(increased_samples)} samples with increased confidence.")