#!/usr/bin/env python3

import json
import pandas as pd

def compare_confidence_scores():
    """Compare confidence scores between original and error-injected versions"""
    
    print("CONFIDENCE SCORE COMPARISON")
    
    # Load original results
    with open('/home/ubuntu/ray/confidinterp/data/structured_results.jsonl', 'r') as f:
        original_data = [json.loads(line) for line in f]
    
    # Load error-injected results  
    with open('/home/ubuntu/ray/confidinterp/data/structured_results_with_errors.jsonl', 'r') as f:
        error_data = [json.loads(line) for line in f]
    
    # Compare the first example (sample_000)
    original_sample = original_data[0]
    error_sample = error_data[0]
    
    print(f"Original Sample ID: {original_sample['id']}")
    print(f"Error Sample ID: {error_sample['id']}")
    print()
    
    print("CONFIDENCE COMPARISON:")
    print(f"Original confidence: {original_sample['confidence']}")
    print(f"Error-injected confidence: {error_sample['confidence']}")
    print(f"Change: {error_sample['confidence'] - original_sample['confidence']:+.3f}")
    print()
    
    print("ANALYSIS COMPARISON:")
    print("Original analysis:")
    print(f"'{original_sample['analysis_text']}'")
    print()
    print("Error-injected analysis:")
    print(f"'{error_sample['analysis_text']}'")
    print()
    
    print("ERROR INFORMATION:")
    error_info = error_sample.get('error_info', {})
    errors_injected = error_info.get('errors_injected', [])
    
    print(f"Number of errors injected: {len(errors_injected)}")
    for i, error in enumerate(errors_injected, 1):
        print(f"Error {i} ({error['position']}):")
        print(f"Original: {error['original'][:50]}...")
        print(f"Changed:  {error['changed_to'][:50]}...")
        print(f"Reason:   {error['description']}")
        print()
    
    # Also show error positions if available
    error_positions = error_info.get('error_positions', [])
    if error_positions:
        print("ERROR POSITIONS IN CHUNKS:")
        for i, pos in enumerate(error_positions, 1):
            chunk_idx = pos.get('chunk_index', 'unknown')
            position = pos.get('position', 'unknown')
            chunk_text = pos.get('chunk_text', '')[:100]
            print(f"Error {i} found in chunk {chunk_idx} ({position}):")
            print(f"Chunk text: {chunk_text}...")
            print()
    
    return {
        'original_confidence': original_sample['confidence'],
        'error_confidence': error_sample['confidence'],
        'confidence_change': error_sample['confidence'] - original_sample['confidence'],
        'num_errors': len(errors_injected)
    }

if __name__ == "__main__":
    results = compare_confidence_scores()
    
    print("SUMMARY:")
    print(f"- Original confidence: {results['original_confidence']}")
    print(f"- Error-injected confidence: {results['error_confidence']}")
    print(f"- Confidence change: {results['confidence_change']:+.3f}")
    print(f"- Number of errors injected: {results['num_errors']}")
    
    if results['confidence_change'] > 0:
        print(f"Warning: UNEXPECTED: Confidence increased despite errors!")
    elif results['confidence_change'] < 0:
        print(f"EXPECTED: Confidence decreased due to errors")
    else:
        print("→ NEUTRAL: No change in confidence")