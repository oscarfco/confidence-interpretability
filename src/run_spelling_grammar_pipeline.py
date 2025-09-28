#!/usr/bin/env python3
"""
Orchestrator script for the full spelling/grammar error injection pipeline
"""

import argparse
import time
from generate_spelling_grammar_errors_batch import main as run_phase1
from complete_spelling_grammar_generations_batch import main as run_phase2

def main(max_samples=None, max_workers=5, batch_size=10, num_errors=10, output_suffix=None):
    """Run the complete spelling/grammar error injection pipeline"""
    
    print(f"STARTING FULL SPELLING/GRAMMAR ERROR INJECTION PIPELINE")
    print("=" * 80)
    
    start_time = time.time()
    
    # Define file paths based on num_errors if no suffix provided
    if output_suffix is None:
        output_suffix = f"{num_errors}_spelling_grammar_errors"
    
    input_file = "data/structured_results.jsonl"
    intermediate_file = f"data/samples_with_{output_suffix}.jsonl"
    final_output_file = f"data/structured_results_with_{output_suffix}.jsonl"
    
    try:
        # Phase 1: Generate spelling/grammar error-injected samples
        print(f"PHASE 1: BATCH SPELLING/GRAMMAR ERROR GENERATION")
        print("-" * 60)
        
        phase1_start = time.time()
        results_phase1 = run_phase1(
            input_file=input_file,
            output_file=intermediate_file,
            max_samples=max_samples,
            max_workers=max_workers,
            batch_size=batch_size,
            n=num_errors
        )
        phase1_time = time.time() - phase1_start
        
        print(f"Phase 1 completed in {phase1_time:.1f}s")
        print(f"Successfully generated {len(results_phase1)} error-injected samples")
        
        if not results_phase1:
            print(f"Error: No samples were successfully processed in Phase 1. Stopping.")
            return
        
        # Phase 2: Complete generations using local model
        print(f"\n PHASE 2: BATCH COMPLETION GENERATION")
        print("-" * 60)
        
        phase2_start = time.time()
        results_phase2 = run_phase2(
            input_file=intermediate_file,
            output_file=final_output_file
        )
        phase2_time = time.time() - phase2_start
        
        print(f"Phase 2 completed in {phase2_time:.1f}s")
        print(f"Successfully completed {len(results_phase2)} samples")
        
        # Final summary
        total_time = time.time() - start_time
        
        print("\n" + "=" * 80)
        print(f"PIPELINE COMPLETED SUCCESSFULLY!")
        print(f"Total time: {total_time:.1f}s")
        print(f"Phase 1 (Error Generation): {phase1_time:.1f}s")
        print(f"Phase 2 (Completion): {phase2_time:.1f}s")
        print(f"Final samples: {len(results_phase2)}")
        
        # Show sample confidence changes
        if results_phase2:
            print(f"Sample confidence changes:")
            for i, result in enumerate(results_phase2[:5]):  # Show first 5
                original_conf = result['original_confidence']
                new_conf = result['confidence']
                change = result['confidence_change']
                print(f"{result['id']}: {original_conf:.2f} → {new_conf:.2f} (Δ{change:+.3f})")
            
            if len(results_phase2) > 5:
                print(f"... and {len(results_phase2) - 5} more samples")
        
        print(f"Output files:")
        print(f"Error-injected samples: {intermediate_file}")
        print(f"Final results: {final_output_file}")
        
    except Exception as e:
        print(f"Error: Pipeline failed with error: {str(e)}")
        raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full spelling/grammar error injection pipeline")
    parser.add_argument("--max-samples", type=int, help="Maximum number of samples to process")
    parser.add_argument("--max-workers", type=int, default=5, help="Maximum number of worker threads for Phase 1")
    parser.add_argument("--batch-size", type=int, default=10, help="Batch size for rate limiting in Phase 1")
    parser.add_argument("--num-errors", type=int, default=10, help="Number of spelling/grammar errors to inject")
    parser.add_argument("--output-suffix", type=str, help="Custom suffix for output files (e.g., '3_spelling_grammar_errors')")
    
    args = parser.parse_args()
    
    main(
        max_samples=args.max_samples,
        max_workers=args.max_workers,
        batch_size=args.batch_size,
        num_errors=args.num_errors,
        output_suffix=args.output_suffix
    )