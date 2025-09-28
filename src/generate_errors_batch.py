#!/usr/bin/env python3

import json
import asyncio
import aiohttp
import time
from concurrent.futures import ThreadPoolExecutor
import sys
import os

# Add src directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from inject_errors_optimized import inject_errors_for_sample

def load_all_samples(jsonl_file):
    """Load all samples from structured_results.jsonl"""
    samples = []
    with open(jsonl_file, 'r') as f:
        for line in f:
            samples.append(json.loads(line))
    return samples

def process_single_sample_errors(sample_data, n=6):
    """Process a single sample for error injection with retry logic"""
    try:
        print(f"Processing sample {sample_data['id']}...")
        
        # Add some randomized delay to help with rate limiting
        delay = 0.5 + (hash(sample_data['id']) % 100) / 200  # 0.5-1.0 second delay
        time.sleep(delay)
        
        altered_text, error_info = inject_errors_for_sample(sample_data, n)
        
        # Create result object
        result = {
            'id': sample_data['id'],
            'original_sample': sample_data,
            'altered_generation': altered_text, 
            'error_info': error_info,
            'status': 'success'
        }
        
        print(f"✓ Successfully processed {sample_data['id']}")
        return result
        
    except Exception as e:
        print(f"✗ Error processing {sample_data['id']}: {e}")
        return {
            'id': sample_data['id'],
            'original_sample': sample_data,
            'altered_generation': None,
            'error_info': None,
            'status': 'failed',
            'error_message': str(e)
        }

def process_samples_parallel(samples, max_workers=5, batch_size=10):
    """Process samples in parallel with rate limiting"""
    results = []
    total_samples = len(samples)
    
    print(f"Processing {total_samples} samples with {max_workers} workers in batches of {batch_size}")
    
    # Process in batches to control rate limiting
    for batch_start in range(0, total_samples, batch_size):
        batch_end = min(batch_start + batch_size, total_samples)
        batch_samples = samples[batch_start:batch_end]
        
        print(f"\n=== BATCH {batch_start//batch_size + 1}: Samples {batch_start+1}-{batch_end} ===")
        
        # Process batch in parallel
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            batch_results = list(executor.map(process_single_sample_errors, batch_samples))
        
        results.extend(batch_results)
        
        # Progress update
        completed = len(results)
        success_count = sum(1 for r in results if r['status'] == 'success')
        print(f"Batch completed. Overall progress: {completed}/{total_samples} ({completed/total_samples*100:.1f}%)")
        print(f"Success rate so far: {success_count}/{completed} ({success_count/completed*100:.1f}%)")
        
        # Rate limiting pause between batches (except for last batch)
        if batch_end < total_samples:
            print("Pausing 10 seconds between batches for rate limiting...")
            time.sleep(10)
    
    return results

def save_results(results, output_file):
    """Save results to JSONL file"""
    print(f"\nSaving {len(results)} results to {output_file}")
    
    with open(output_file, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')
    
    # Print summary
    success_count = sum(1 for r in results if r['status'] == 'success')
    failed_count = len(results) - success_count
    
    print(f"✓ Saved {len(results)} samples")
    print(f"Success: {success_count}")
    print(f"Failed: {failed_count}")
    
    if failed_count > 0:
        print(f"\nFailed samples:")
        for result in results:
            if result['status'] == 'failed':
                print(f"- {result['id']}: {result.get('error_message', 'Unknown error')}")

def main(max_samples=None, max_workers=5, batch_size=10):
    """Main function for batch error generation"""
    print("PHASE 1: BATCH ERROR GENERATION")
    
    # Load samples
    print("Loading samples from structured_results.jsonl...")
    all_samples = load_all_samples('/home/ubuntu/ray/confidinterp/data/structured_results.jsonl')
    
    # Limit samples if specified
    if max_samples is not None:
        all_samples = all_samples[:max_samples]
        print(f"Limited to first {max_samples} samples")
    
    total_samples = len(all_samples)
    print(f"Processing {total_samples} samples")
    
    # Process samples in parallel
    results = process_samples_parallel(all_samples, max_workers=max_workers, batch_size=batch_size)
    
    # Save results
    output_file = '/home/ubuntu/ray/confidinterp/data/samples_with_6_errors.jsonl'
    save_results(results, output_file)
    
    print(f"\n Phase 1 complete! Error-injected samples saved to: {output_file}")
    return results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate errors for all samples in parallel")
    parser.add_argument("--max-samples", type=int, help="Maximum number of samples to process")
    parser.add_argument("--max-workers", type=int, default=5, help="Maximum number of parallel workers")
    parser.add_argument("--batch-size", type=int, default=10, help="Number of samples per batch")
    
    args = parser.parse_args()
    
    main(max_samples=args.max_samples, max_workers=args.max_workers, batch_size=args.batch_size)