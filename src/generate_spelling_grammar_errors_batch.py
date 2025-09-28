#!/usr/bin/env python3
"""
Phase 1: Batch generation of spelling/grammar error-injected reasoning traces using OpenAI
"""

import json
import re
import time
import random
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from inject_spelling_grammar_errors_optimized import inject_spelling_grammar_errors_optimized, compute_error_chunk_positions

def load_samples(file_path, max_samples=None):
    """Load samples from JSONL file"""
    samples = []
    with open(file_path, 'r') as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            samples.append(json.loads(line))
    return samples

def extract_think_content(reasoning_text):
    """Extract the <think> content from reasoning text"""
    think_match = re.search(r'<think>(.*?)</think>', reasoning_text, re.DOTALL)
    if think_match:
        return think_match.group(1).strip()
    else:
        # If no <think> tags, use the full reasoning text
        return reasoning_text

def process_single_sample_spelling_grammar_errors(sample, n=10):
    """Process a single sample to inject spelling/grammar errors with retry logic"""
    sample_id = sample['id']
    
    try:
        # Add random delay to avoid rate limiting
        time.sleep(random.uniform(0.5, 2.0))
        
        print(f"Processing sample {sample_id}...")
        
        # Extract thinking content
        thinking_content = extract_think_content(sample['reasoning_text'])
        
        # Inject spelling/grammar errors
        modified_thinking, error_info = inject_spelling_grammar_errors_optimized(thinking_content, n=n)
        
        if not error_info:
            print(f"Warning: No spelling/grammar errors detected for {sample_id}")
            return None
        
        # Remove <changed> tags for clean output
        cleaned_thinking = re.sub(r'<changed>(.*?)</changed>', r'\1', modified_thinking)
        
        # Create the modified sample (preserve all original fields like logical error script)
        result = sample.copy()  # Start with all original fields
        result.update({
            'id': f"{sample_id}_with_spelling_grammar_errors",
            'original_id': sample_id,
            'original_reasoning': sample['reasoning_text'],
            'modified_thinking': cleaned_thinking,
            'error_info': {
                'original_confidence': sample.get('confidence', 0.0),
                'error_positions': error_info,  # List of error descriptions
                'errors_injected': error_info   # Same as error_positions for consistency
            },
            'error_count': len(error_info)
        })
        
        print(f"✓ Successfully processed {sample_id}")
        return result
        
    except Exception as e:
        print(f"✗ Failed to process {sample_id}: {str(e)}")
        return None

def process_samples_parallel(samples, max_workers=5, batch_size=10, n=10):
    """Process samples in parallel with batching for rate limiting"""
    results = []
    
    print(f"Processing {len(samples)} samples with {max_workers} workers in batches of {batch_size}")
    
    # Process samples in batches
    for i in range(0, len(samples), batch_size):
        batch = samples[i:i + batch_size]
        batch_num = (i // batch_size) + 1
        total_batches = (len(samples) + batch_size - 1) // batch_size
        
        print(f"\n=== BATCH {batch_num}: Samples {i+1}-{min(i+batch_size, len(samples))} ===")
        
        # Process batch in parallel
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks in the batch
            future_to_sample = {
                executor.submit(process_single_sample_spelling_grammar_errors, sample, n): sample 
                for sample in batch
            }
            
            # Collect results
            batch_results = []
            for future in as_completed(future_to_sample):
                result = future.result()
                if result:
                    batch_results.append(result)
            
            results.extend(batch_results)
        
        print(f"Batch completed. Overall progress: {len(results)}/{len(samples)} ({len(results)/len(samples)*100:.1f}%)")
        print(f"Success rate so far: {len(results)}/{i+len(batch)} ({len(results)/(i+len(batch))*100:.1f}%)")
        
        # Rate limiting between batches
        if batch_num < total_batches:
            print("Pausing 10 seconds between batches for rate limiting...")
            time.sleep(10)
    
    return results

def save_results(results, output_file):
    """Save results to JSONL file"""
    print(f"\nSaving {len(results)} results to {output_file}")
    
    with open(output_file, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')
    
    print(f"✓ Saved {len(results)} samples")

def main(input_file="data/structured_results.jsonl", 
         output_file="data/samples_with_spelling_grammar_errors.jsonl",
         max_samples=None, max_workers=5, batch_size=10, n=10):
    """Main function for batch error generation"""
    
    print("PHASE 1: BATCH SPELLING/GRAMMAR ERROR GENERATION")
    
    # Load samples
    print(f"Loading samples from {input_file}...")
    all_samples = load_samples(input_file, max_samples)
    
    if max_samples:
        print(f"Limited to first {max_samples} samples")
    
    print(f"Processing {len(all_samples)} samples")
    
    # Process samples
    results = process_samples_parallel(all_samples, max_workers, batch_size, n)
    
    # Save results
    save_results(results, output_file)
    
    # Summary
    success_count = len(results)
    total_count = len(all_samples)
    failed_count = total_count - success_count
    
    print(f"\n✓ Saved {success_count} samples")
    print(f"Success: {success_count}")
    print(f"Failed: {failed_count}")
    
    print(f"Phase 1 complete! Spelling/grammar error-injected samples saved to: {output_file}")
    
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate spelling/grammar error-injected samples")
    parser.add_argument("--input-file", default="data/structured_results.jsonl", help="Input JSONL file")
    parser.add_argument("--output-file", default="data/samples_with_spelling_grammar_errors.jsonl", help="Output JSONL file")
    parser.add_argument("--max-samples", type=int, help="Maximum number of samples to process")
    parser.add_argument("--max-workers", type=int, default=5, help="Maximum number of worker threads")
    parser.add_argument("--batch-size", type=int, default=10, help="Batch size for rate limiting")
    parser.add_argument("--num-errors", type=int, default=10, help="Number of spelling/grammar errors to inject")
    
    args = parser.parse_args()
    
    main(
        input_file=args.input_file,
        output_file=args.output_file, 
        max_samples=args.max_samples,
        max_workers=args.max_workers,
        batch_size=args.batch_size,
        n=args.num_errors
    )