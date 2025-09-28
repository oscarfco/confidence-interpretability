#!/usr/bin/env python3

import json
import re
import sys
import os
from transformers import AutoTokenizer, pipeline
import torch

# Add src directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from RLCR.system_prompts import TABC_PROMPT

# Global variables for model (initialized once)
tokenizer = None
generation_pipeline = None
model_loaded = False

def initialize_model():
    """Initialize the model components using transformers (same as inject_errors_and_regenerate.py)"""
    global tokenizer, generation_pipeline, model_loaded
    
    if model_loaded:
        return
    
    model_name = "mehuldamani/big-math-digits-v2-brier-base-tabc"
    
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    # Set pad token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print("Loading model and creating pipeline (this may take a while)...")
    
    # Check if CUDA is available
    device = 0 if torch.cuda.is_available() else -1
    
    generation_pipeline = pipeline(
        "text-generation",
        model=model_name,
        tokenizer=tokenizer,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device=device,
        trust_remote_code=True
    )
    
    print(f"Device set to use cuda:0" if device == 0 else "Device set to use CPU")
    
    model_loaded = True

def remove_changed_tags(text):
    """Remove <changed> and </changed> tags from text"""
    return re.sub(r'<changed>(.*?)</changed>', r'\1', text, flags=re.DOTALL)

def extract_up_to_analysis(text):
    """Extract text up to but not including the <analysis> tag"""
    analysis_match = re.search(r'<analysis>', text)
    if analysis_match:
        return text[:analysis_match.start()].strip()
    return text

def extract_thinking_section(text):
    """Extract content from <think> tags"""
    think_match = re.search(r'<think>(.*?)</think>', text, re.DOTALL)
    if think_match:
        return think_match.group(1).strip()
    return ""

def regenerate_analysis_and_confidence(partial_text, question):
    """Use transformers pipeline to regenerate analysis and confidence from partial text"""
    
    # Create the prompt for regeneration using the same format as the original
    user_content = f"\n\nPROBLEM: {question}\n\n"
    
    # Format as a chat template similar to the original approach
    messages = [
        {"role": "system", "content": TABC_PROMPT},
        {"role": "user", "content": user_content}
    ]
    
    # Apply chat template
    prompt_text = tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    
    # Combine with partial text to continue generation
    full_prompt = prompt_text + partial_text
    
    # Generate completion
    generation_params = {
        "max_new_tokens": 1000,
        "temperature": 0.0,
        "do_sample": False,
        "pad_token_id": tokenizer.eos_token_id,
        "return_full_text": False
    }
    
    outputs = generation_pipeline(full_prompt, **generation_params)
    
    if isinstance(outputs, list) and len(outputs) > 0:
        generation_text = outputs[0]["generated_text"]
    else:
        generation_text = ""
    
    return generation_text

def process_single_sample_completion(sample_with_errors):
    """Process a single sample with errors to complete the generation"""
    try:
        sample_id = sample_with_errors['id']
        original_sample = sample_with_errors['original_sample']
        altered_generation = sample_with_errors['altered_generation']
        error_info = sample_with_errors['error_info']
        
        print(f"Completing sample {sample_id}...")
        
        # Clean up the altered text
        cleaned_text = remove_changed_tags(altered_generation)
        partial_text = extract_up_to_analysis(cleaned_text)
        
        # Regenerate analysis and confidence
        completion = regenerate_analysis_and_confidence(partial_text, original_sample['question'])
        
        # Combine partial text with completion
        if '<analysis>' in completion and '<confidence>' in completion:
            full_regenerated_text = completion
        else:
            full_regenerated_text = partial_text + "\n\n" + completion
        
        # Parse the regenerated sections
        new_thinking_match = re.search(r'<think>(.*?)</think>', full_regenerated_text, re.DOTALL)
        new_answer_match = re.search(r'<answer>(.*?)</answer>', full_regenerated_text, re.DOTALL)
        new_analysis_match = re.search(r'<analysis>(.*?)</analysis>', full_regenerated_text, re.DOTALL)
        new_confidence_match = re.search(r'<confidence>(.*?)</confidence>', full_regenerated_text, re.DOTALL)
        
        # Extract altered thinking from cleaned text
        altered_thinking = extract_thinking_section(cleaned_text)
        new_reasoning_text = new_thinking_match.group(1).strip() if new_thinking_match else altered_thinking
        new_answer_text = new_answer_match.group(1).strip() if new_answer_match else original_sample['answer_text']
        new_analysis_text = new_analysis_match.group(1).strip() if new_analysis_match else ""
        new_confidence_text = new_confidence_match.group(1).strip() if new_confidence_match else ""
        
        try:
            new_confidence = float(new_confidence_text.strip())
        except (ValueError, TypeError):
            new_confidence = 0.0
        
        # Extract error positions from enhanced error info
        error_positions = []
        if 'errors' in error_info:
            for error in error_info['errors']:
                if 'chunk_index' in error:  # Enhanced error info has chunk data
                    error_positions.append({
                        'chunk_index': error['chunk_index'],
                        'chunk_text': error.get('chunk_text', ''),
                        'position': error.get('position', 'unknown'),
                        'original': error.get('original', ''),
                        'changed_to': error.get('changed_to', ''),
                        'description': error.get('description', ''),
                        'char_range': error.get('char_range', (0, 0)),
                        'token_range': error.get('token_range', (0, 0))
                    })
        
        # Create the new structured object based on the original
        new_structured_obj = original_sample.copy()
        new_structured_obj.update({
            'id': f"{original_sample['id']}_with_errors",
            'generation': full_regenerated_text,
            'reasoning_text': new_reasoning_text,
            'answer_text': new_answer_text,
            'analysis_text': new_analysis_text,
            'confidence_text': new_confidence_text,
            'confidence': new_confidence,
            'answer_value': new_answer_text,
            'error_info': {
                'original_confidence': original_sample['confidence'],
                'error_positions': error_positions,
                'errors_injected': error_info.get('errors', [])
            }
        })
        
        print(f"✓ {sample_id}: {original_sample['confidence']:.2f} → {new_confidence:.2f} (Δ{new_confidence - original_sample['confidence']:.3f})")
        
        return new_structured_obj
        
    except Exception as e:
        print(f"✗ Error completing {sample_with_errors['id']}: {e}")
        return None

def load_samples_with_errors(input_file):
    """Load samples with errors from Phase 1"""
    samples = []
    with open(input_file, 'r') as f:
        for line in f:
            sample = json.loads(line)
            if sample['status'] == 'success':  # Only process successful error injections
                samples.append(sample)
            else:
                print(f"Skipping failed sample: {sample['id']}")
    return samples

def save_final_results(results, output_file):
    """Save final results to JSONL file"""
    print(f"\nSaving {len(results)} completed samples to {output_file}")
    
    with open(output_file, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')
    
    # Calculate statistics
    confidence_changes = []
    for result in results:
        original_conf = result['error_info']['original_confidence']
        new_conf = result['confidence']
        change = new_conf - original_conf
        confidence_changes.append(change)
    
    if confidence_changes:
        avg_change = sum(confidence_changes) / len(confidence_changes)
        print(f"\n FINAL STATISTICS:")
        print(f"Samples processed: {len(results)}")
        print(f"Average confidence change: {avg_change:.3f}")
        print(f"Confidence increased: {sum(1 for c in confidence_changes if c > 0)}")
        print(f"Confidence decreased: {sum(1 for c in confidence_changes if c < 0)}")
        print(f"Confidence unchanged: {sum(1 for c in confidence_changes if c == 0)}")

def main(input_file=None):
    """Main function for batch completion generation"""
    print("PHASE 2: BATCH COMPLETION GENERATION")
    
    if input_file is None:
        input_file = '/home/ubuntu/ray/confidinterp/data/samples_with_6_errors.jsonl'
    
    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"Error: Input file not found: {input_file}")
        print("Please run Phase 1 (generate_errors_batch.py) first!")
        return
    
    # Load samples with errors
    print(f"Loading samples with errors from {input_file}...")
    samples_with_errors = load_samples_with_errors(input_file)
    total_samples = len(samples_with_errors)
    print(f"Loaded {total_samples} successful samples to complete")
    
    if total_samples == 0:
        print(f"Error: No successful samples found to process!")
        return
    
    # Initialize model once
    initialize_model()
    
    # Process all samples
    print(f"\nProcessing {total_samples} samples for completion...")
    completed_results = []
    successful_count = 0
    failed_count = 0
    
    for i, sample_with_errors in enumerate(samples_with_errors):
        print(f"\n=== SAMPLE {i+1}/{total_samples} ===")
        
        result = process_single_sample_completion(sample_with_errors)
        if result is not None:
            completed_results.append(result)
            successful_count += 1
        else:
            failed_count += 1
    
    # Save final results
    output_file = '/home/ubuntu/ray/confidinterp/data/structured_results_with_6_errors.jsonl'
    save_final_results(completed_results, output_file)
    
    print(f"\n Phase 2 complete!")
    print(f"Success rate: {successful_count}/{total_samples} ({successful_count/total_samples*100:.1f}%)")
    print(f"Failed samples: {failed_count}")
    print(f"Final results saved to: {output_file}")
    
    return completed_results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Complete generations for error-injected samples")
    parser.add_argument("--input-file", type=str, help="Input file with error-injected samples")
    
    args = parser.parse_args()
    
    main(input_file=args.input_file)