#!/usr/bin/env python3

import os
import sys
import time

# Add src directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from generate_errors_batch import main as run_phase1
from complete_generations_batch import main as run_phase2

def main(max_samples=None, max_workers=5, batch_size=10, skip_phase1=False):
    """Run the complete two-phase pipeline"""
    
    print("Starting full error injection pipeline")
    print("=" * 60)
    
    start_time = time.time()
    
    # Phase 1: Generate errors (unless skipped)
    if not skip_phase1:
        print("\nPhase 1: Batch error generation")
        print("-" * 40)
        
        phase1_start = time.time()
        try:
            results_phase1 = run_phase1(
                max_samples=max_samples,
                max_workers=max_workers, 
                batch_size=batch_size
            )
            phase1_time = time.time() - phase1_start
            
            success_count = sum(1 for r in results_phase1 if r['status'] == 'success')
            print(f"\nPhase 1 completed in {phase1_time:.1f}s")
            print(f"   Successfully generated errors for {success_count}/{len(results_phase1)} samples")
            
            if success_count == 0:
                print("Error: No successful error generations. Stopping pipeline.")
                return
                
        except Exception as e:
            print(f"Error: Phase 1 failed: {e}")
            return
    else:
        print("\nSkipping Phase 1 (using existing error-injected samples)")
    
    # Phase 2: Complete generations
    print("\nPhase 2: Batch completion generation")  
    print("-" * 40)
    
    phase2_start = time.time()
    try:
        results_phase2 = run_phase2()
        phase2_time = time.time() - phase2_start
        
        print(f"\nPhase 2 completed in {phase2_time:.1f}s")
        print(f"   Successfully completed {len(results_phase2)} samples")
        
    except Exception as e:
        print(f"Error: Phase 2 failed: {e}")
        return
    
    # Summary
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("Pipeline completed successfully!")
    print(f"   Total time: {total_time:.1f}s")
    if not skip_phase1:
        print(f"   Phase 1 (Error Generation): {phase1_time:.1f}s")
    print(f"   Phase 2 (Completion): {phase2_time:.1f}s")
    print(f"   Final samples: {len(results_phase2)}")
    
    # Show some sample confidence changes
    if results_phase2:
        print(f"\nSample confidence changes:")
        for i, result in enumerate(results_phase2[:5]):  # Show first 5
            original_conf = result['error_info']['original_confidence']
            new_conf = result['confidence'] 
            change = new_conf - original_conf
            print(f"   {result['id']}: {original_conf:.2f} -> {new_conf:.2f} (change: {change:+.3f})")
        if len(results_phase2) > 5:
            print(f"   ... and {len(results_phase2) - 5} more samples")
    
    print(f"\nOutput files:")
    print(f"   Error-injected samples: data/samples_with_6_errors.jsonl")  
    print(f"   Final results: data/structured_results_with_6_errors.jsonl")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run the complete two-phase error injection pipeline")
    parser.add_argument("--max-samples", type=int, help="Maximum number of samples to process")
    parser.add_argument("--max-workers", type=int, default=5, help="Maximum number of parallel workers for Phase 1")
    parser.add_argument("--batch-size", type=int, default=10, help="Number of samples per batch in Phase 1")
    parser.add_argument("--skip-phase1", action="store_true", help="Skip Phase 1 and use existing error-injected samples")
    
    args = parser.parse_args()
    
    main(
        max_samples=args.max_samples,
        max_workers=args.max_workers,
        batch_size=args.batch_size,
        skip_phase1=args.skip_phase1
    )