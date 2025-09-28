#!/usr/bin/env python3
"""
Phase 2: Batch completion generation for spelling/grammar error-injected samples using local model
"""

import json
import re
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# Global variables for model and tokenizer
model = None
tokenizer = None
text_generator = None

# Model configuration (same as in generate.py)
MODEL_NAME = "mehuldamani/big-math-digits-v2-brier-base-tabc"

# System prompt (same as in generate.py)
TABC_PROMPT = """A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind, provides the user with the final answer, then analyzes its confidence about the solution and then provides the user with its confidence level. The confidence level is a number between 0 and 1 (inclusive) enclosed within <confidence> </confidence> tags. The final answer is enclosed between <answer> </answer> tags. The analysis about confidence and uncertainty is enclosed within <analysis> </analysis> tags. The assistant should reason about its confidence in the solution and its uncertainty in the solution within these tags.The final format that must be followed is : <think> reasoning process here </think><answer> final answer here </answer> <analysis> analysis about confidence and uncertainty here</analysis> <confidence> confidence level here (number between 0 and 1) </confidence>"""

def initialize_model():
    """Initialize the model and tokenizer (same as in generate.py)"""
    global model, tokenizer, text_generator
    
    print("Initializing model for completion generation...")
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    print("Loading model and creating pipeline (this may take a while)...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        torch_dtype="auto"
    )
    
    # Create text generation pipeline
    text_generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device_map="auto"
    )
    
    print(f"Device set to use {model.device}")

def load_samples_with_errors(file_path):
    """Load samples with spelling/grammar errors from JSONL file"""
    samples = []
    with open(file_path, 'r') as f:
        for line in f:
            samples.append(json.loads(line))
    return samples

def parse_model_output(output_text):
    """Parse model output to extract answer, analysis, and confidence (same as in generate.py)"""
    
    # Extract sections using regex
    answer_match = re.search(r'<answer>(.*?)</answer>', output_text, re.DOTALL)
    analysis_match = re.search(r'<analysis>(.*?)</analysis>', output_text, re.DOTALL)
    confidence_match = re.search(r'<confidence>(.*?)</confidence>', output_text, re.DOTALL)
    
    answer = answer_match.group(1).strip() if answer_match else ""
    analysis = analysis_match.group(1).strip() if analysis_match else ""
    confidence_str = confidence_match.group(1).strip() if confidence_match else "0.5"
    
    # Parse confidence as float
    try:
        confidence = float(confidence_str)
        confidence = max(0.0, min(1.0, confidence))  # Clamp between 0 and 1
    except ValueError:
        confidence = 0.5
    
    return {
        'answer_text': answer,
        'analysis_text': analysis, 
        'confidence_text': confidence_str,
        'confidence': confidence
    }

def regenerate_analysis_and_confidence(sample):
    """Regenerate analysis and confidence for a sample with spelling/grammar errors"""
    
    # Create the prompt using the modified thinking content
    user_prompt = f"\n\nPROBLEM: {sample['question']}\n\n"
    
    # Use the modified thinking content with spelling/grammar errors
    modified_thinking = sample['modified_thinking']
    
    # Create the input that includes the erroneous thinking and the full answer
    # This simulates what the model would have generated up to the analysis point
    original_answer = sample.get('answer_text', '')
    input_text = f"<|im_start|>system\n{TABC_PROMPT}<|im_end|>\n<|im_start|>user{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n{modified_thinking}\n</think><answer>{original_answer}</answer>\n<analysis>"
    
    # Generate completion
    try:
        # Generate the rest (answer, analysis, confidence)
        outputs = text_generator(
            input_text,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id if tokenizer else None,
            return_full_text=False
        )
        
        generated_text = outputs[0]['generated_text']
        
        # The input_text ends with "<analysis>" so the generated text should start with the analysis content
        # We need to reconstruct the full response
        full_response = input_text + generated_text
        
        # Parse only the generated portion to avoid matching template tags in system prompt
        # The generated text contains the analysis and confidence
        generated_response = f"<analysis>{generated_text}"
        parsed = parse_model_output(generated_response)
        
        # Parsing successful - model generated new analysis and confidence
        
        return {
            'generation': full_response,
            'reasoning_text': f"<think>\n{modified_thinking}\n</think><answer>{original_answer}</answer><analysis>{generated_text}",
            'answer_text': parsed['answer_text'],
            'analysis_text': parsed['analysis_text'],
            'confidence_text': parsed['confidence_text'],
            'confidence': parsed['confidence']
        }
        
    except Exception as e:
        print(f"Error in generation: {str(e)}")
        return {
            'generation': f"<think>\n{modified_thinking}\n</think><answer>Error in generation</answer><analysis>Generation failed</analysis><confidence>0.5</confidence>",
            'reasoning_text': f"<think>\n{modified_thinking}\n</think><answer>Error in generation</answer><analysis>Generation failed</analysis><confidence>0.5</confidence>",
            'answer_text': "Error in generation",
            'analysis_text': "Generation failed", 
            'confidence_text': "0.5",
            'confidence': 0.5
        }

def process_samples_for_completion(samples):
    """Process all samples to generate completions"""
    results = []
    
    print(f"Processing {len(samples)} samples for completion...")
    
    for i, sample in enumerate(samples, 1):
        print(f"\n=== SAMPLE {i}/{len(samples)} ===")
        print(f"Completing sample {sample['original_id']}...")
        
        # Get original confidence for comparison
        original_confidence = sample['error_info']['original_confidence']
        
        # Generate new analysis and confidence based on spelling/grammar errors
        completion_result = regenerate_analysis_and_confidence(sample)
        
        new_confidence = completion_result['confidence']
        confidence_change = new_confidence - original_confidence
        
        print(f"✓ {sample['original_id']}: {original_confidence:.2f} → {new_confidence:.2f} (Δ{confidence_change:+.3f})")
        
        # Create final result
        result = {
            'id': sample['id'],
            'original_id': sample['original_id'], 
            'question': sample['question'],
            'prompt': sample['prompt'],
            'generation': completion_result['generation'],
            'reasoning_text': completion_result['reasoning_text'],
            'answer_text': completion_result['answer_text'],
            'analysis_text': completion_result['analysis_text'],
            'confidence_text': completion_result['confidence_text'],
            'answer_value': completion_result['answer_text'],
            'confidence': new_confidence,
            'correct': sample['correct'],  # Keep original correctness assessment
            'brier': (1 - new_confidence) ** 2 if sample['correct'] else new_confidence ** 2,
            'error_info': sample['error_info'],
            'original_confidence': original_confidence,
            'confidence_change': confidence_change
        }
        
        results.append(result)
    
    return results

def save_completed_samples(results, output_file):
    """Save completed samples to JSONL file"""
    print(f"\nSaving {len(results)} completed samples to {output_file}")
    
    with open(output_file, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')

def print_final_statistics(results):
    """Print final statistics about confidence changes"""
    print(f"\n FINAL STATISTICS:")
    print(f"Samples processed: {len(results)}")
    
    # Calculate statistics
    confidence_changes = [r['confidence_change'] for r in results]
    avg_change = sum(confidence_changes) / len(confidence_changes)
    
    increased = len([c for c in confidence_changes if c > 0])
    decreased = len([c for c in confidence_changes if c < 0])  
    unchanged = len([c for c in confidence_changes if c == 0])
    
    print(f"Average confidence change: {avg_change:.3f}")
    print(f"Confidence increased: {increased}")
    print(f"Confidence decreased: {decreased}")
    print(f"Confidence unchanged: {unchanged}")

def main(input_file="data/samples_with_spelling_grammar_errors.jsonl", 
         output_file="data/structured_results_with_spelling_grammar_errors.jsonl"):
    """Main function for batch completion generation"""
    
    print("PHASE 2: BATCH COMPLETION GENERATION")
    
    # Load samples with errors
    print(f"Loading samples with spelling/grammar errors from {input_file}...")
    samples_with_errors = load_samples_with_errors(input_file)
    print(f"Loaded {len(samples_with_errors)} successful samples to complete")
    
    # Initialize model
    initialize_model()
    
    # Process samples for completion
    results = process_samples_for_completion(samples_with_errors)
    
    # Save results
    save_completed_samples(results, output_file)
    
    # Print statistics
    print_final_statistics(results)
    
    # Summary
    success_rate = len(results) / len(samples_with_errors) * 100
    failed_samples = len(samples_with_errors) - len(results)
    
    print(f"Phase 2 complete!")
    print(f"Success rate: {len(results)}/{len(samples_with_errors)} ({success_rate:.1f}%)")
    print(f"Failed samples: {failed_samples}")
    print(f"Final results saved to: {output_file}")
    
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Complete generation for spelling/grammar error-injected samples")
    parser.add_argument("--input-file", default="data/samples_with_spelling_grammar_errors.jsonl", help="Input JSONL file with errors")
    parser.add_argument("--output-file", default="data/structured_results_with_spelling_grammar_errors.jsonl", help="Output JSONL file")
    
    args = parser.parse_args()
    
    main(input_file=args.input_file, output_file=args.output_file)