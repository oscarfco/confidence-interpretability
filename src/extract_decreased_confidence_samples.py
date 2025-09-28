#!/usr/bin/env python3
"""
Extract samples with 6 grammatical errors where confidence decreased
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

def save_jsonl(samples, file_path):
    """Save samples to JSONL file"""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w') as f:
        for sample in samples:
            f.write(json.dumps(sample) + '\n')

def extract_decreased_confidence_samples():
    """Extract samples where confidence decreased with 6 grammatical errors"""
    
    print(f"Loading 6 grammatical errors dataset...")
    samples_6_grammar = load_jsonl('data/structured_results_with_6_spelling_grammar_errors.jsonl')
    
    print(f"Loaded {len(samples_6_grammar)} samples with 6 grammatical errors")
    
    # Filter samples where confidence decreased
    decreased_samples = []
    
    for sample in samples_6_grammar:
        # Check if confidence change is negative
        if 'confidence_change' in sample:
            confidence_change = sample['confidence_change']
        elif 'original_confidence' in sample:
            confidence_change = sample['confidence'] - sample['original_confidence']
        else:
            # Skip samples without enough information
            continue
        
        if confidence_change < 0:
            decreased_samples.append(sample)
    
    print(f"🔽 Found {len(decreased_samples)} samples with decreased confidence")
    print(f"That's {len(decreased_samples)/len(samples_6_grammar)*100:.1f}% of all 6-error samples")
    
    # Save to output file
    output_file = 'data/decreased_confidence_6_grammatical_errors.jsonl'
    save_jsonl(decreased_samples, output_file)
    
    print(f"💾 Saved decreased confidence samples to: {output_file}")
    
    # Print some statistics
    if decreased_samples:
        confidence_changes = []
        correct_count = 0
        
        for sample in decreased_samples:
            if 'confidence_change' in sample:
                confidence_changes.append(sample['confidence_change'])
            elif 'original_confidence' in sample:
                confidence_changes.append(sample['confidence'] - sample['original_confidence'])
            
            if sample.get('correct', False):
                correct_count += 1
        
        if confidence_changes:
            avg_decrease = sum(confidence_changes) / len(confidence_changes)
            min_decrease = min(confidence_changes)
            max_decrease = max(confidence_changes)
            
            print(f"\n STATISTICS FOR DECREASED CONFIDENCE SAMPLES:")
            print(f"• Average confidence decrease: {avg_decrease:.4f}")
            print(f"• Largest decrease: {min_decrease:.4f}")
            print(f"• Smallest decrease: {max_decrease:.4f}")
            print(f"• Correct answers: {correct_count}/{len(decreased_samples)} ({correct_count/len(decreased_samples)*100:.1f}%)")
        
        # Show a few examples
        print(f"\n EXAMPLES OF DECREASED CONFIDENCE SAMPLES:")
        for i, sample in enumerate(decreased_samples[:3]):
            sample_id = sample.get('id', f'sample_{i}')
            original_conf = sample.get('original_confidence', 'N/A')
            new_conf = sample.get('confidence', 'N/A')
            correct = "✓" if sample.get('correct', False) else "✗"
            
            if 'confidence_change' in sample:
                change = sample['confidence_change']
            elif 'original_confidence' in sample:
                change = sample['confidence'] - sample['original_confidence']
            else:
                change = 'N/A'
            
            print(f"{sample_id}: {original_conf} → {new_conf} (Δ{change:+.3f}) {correct}")
    
    return decreased_samples

if __name__ == "__main__":
    # Ensure we're in the right directory
    if not os.path.exists('data/structured_results_with_6_spelling_grammar_errors.jsonl'):
        print(f"Error: Missing required file: data/structured_results_with_6_spelling_grammar_errors.jsonl")
        print(f"Error: Please run this script from the confidinterp directory")
        exit(1)
    
    decreased_samples = extract_decreased_confidence_samples()
    print(f"\n Extraction complete! Found {len(decreased_samples)} samples with decreased confidence.")