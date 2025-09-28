#!/usr/bin/env python3

import json
import re
import sys
import os

# Add paths for imports
sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'RLCR'))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'thought-anchors'))

from inject_errors_optimized import inject_errors_for_sample
from system_prompts import TABC_PROMPT
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

# Import specific chunking functions from parse.py (avoiding the utils dependency)
def split_content_with_positions(content_text: str, start_offset: int = 0):
    """
    Split content into chunks while keeping track of original character positions.
    (Copied from parse.py to avoid utils dependency)
    """
    content = content_text
    
    # Define patterns for chunk boundaries
    sentence_ending_tokens = [".", "?", "!"]
    paragraph_ending_patterns = ["\n\n", "\r\n\r\n"]

    # Split the content into chunks while tracking absolute positions
    chunks = []
    char_ranges = []
    current_chunk = ""
    chunk_start_pos = start_offset

    # Process the content character by character
    i = 0
    while i < len(content):
        current_chunk += content[i]

        # Check for paragraph endings
        is_paragraph_end = False
        for pattern in paragraph_ending_patterns:
            if (
                i + len(pattern) <= len(content)
                and content[i : i + len(pattern)] == pattern
            ):
                is_paragraph_end = True
                break

        # Check for sentence endings followed by space or newline
        is_sentence_end = False
        if i < len(content) - 1 and content[i] in sentence_ending_tokens:
            next_char = content[i + 1]
            if next_char == " " or next_char == "\n":
                is_sentence_end = True

        # If we found a boundary, add the chunk and reset
        if is_paragraph_end or is_sentence_end:
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
                # Include all characters up to the end of current chunk (including whitespace after)
                chunk_end_pos = start_offset + i + 1
                char_ranges.append((chunk_start_pos, chunk_end_pos))
                
                # Start next chunk immediately after this one (no gaps)
                chunk_start_pos = chunk_end_pos
                current_chunk = ""

        i += 1

    # Add final chunk if exists
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
        char_ranges.append((chunk_start_pos, start_offset + len(content)))

    # Merge small chunks (less than 10 characters) and update ranges
    i = 0
    while i < len(chunks):
        if len(chunks[i]) < 10 and len(chunks) > 1:
            # If this is the last chunk, merge with previous chunk if possible
            if i == len(chunks) - 1:
                if i > 0:
                    chunks[i - 1] = chunks[i - 1] + " " + chunks[i]
                    char_ranges[i - 1] = (char_ranges[i - 1][0], char_ranges[i][1])
                    chunks.pop(i)
                    char_ranges.pop(i)
            # Otherwise merge with the next chunk
            else:
                chunks[i + 1] = chunks[i] + " " + chunks[i + 1]
                char_ranges[i + 1] = (char_ranges[i][0], char_ranges[i + 1][1])
                chunks.pop(i)
                char_ranges.pop(i)
                # Don't increment i since we need to check the new merged chunk
        else:
            i += 1

    # Post-process to ensure no gaps between chunks (all tokens covered)
    for i in range(len(char_ranges) - 1):
        # If there's a gap between this chunk and the next, extend this chunk to cover it
        if char_ranges[i][1] < char_ranges[i + 1][0]:
            char_ranges[i] = (char_ranges[i][0], char_ranges[i + 1][0])

    return chunks, char_ranges

def get_chunk_token_ranges(text: str, chunk_ranges: list, tokenizer) -> list:
    """Convert character positions to token indices, ensuring all tokens are covered"""
    if not chunk_ranges:
        return []
    
    chunk_token_ranges = []
    
    for chunk_start, chunk_end in chunk_ranges:
        # Get token indices by encoding text up to positions
        chunk_start_tokens = tokenizer.encode(text[:chunk_start], add_special_tokens=False)
        chunk_start_token_idx = len(chunk_start_tokens)
        
        chunk_end_tokens = tokenizer.encode(text[:chunk_end], add_special_tokens=False)
        chunk_end_token_idx = len(chunk_end_tokens)
        
        chunk_token_ranges.append((chunk_start_token_idx, chunk_end_token_idx))
    
    return chunk_token_ranges

def extract_section_with_positions(text: str, start_tag: str, end_tag: str):
    """Extract a section between tags and return its position in the original text."""
    start_idx = text.find(start_tag)
    end_idx = text.find(end_tag)
    
    if start_idx == -1 or end_idx == -1:
        return "", (0, 0)
    
    content_start = start_idx + len(start_tag)
    content_end = end_idx
    
    # Skip leading/trailing whitespace but track actual positions
    content = text[content_start:content_end]
    stripped_content = content.strip()
    
    # Find the actual start and end of stripped content
    if stripped_content:
        actual_start = content_start + content.find(stripped_content)
        actual_end = actual_start + len(stripped_content)
    else:
        actual_start = content_start
        actual_end = content_start
    
    return stripped_content, (actual_start, actual_end)

# -------- SETUP (same as generate.py) --------
model = "mehuldamani/big-math-digits-v2-brier-base-tabc"
sys_prompt = TABC_PROMPT
# Initialize later to avoid import-time errors
tokenizer = None
generation_pipeline = None

def initialize_model():
    """Initialize the model components using transformers"""
    global tokenizer, generation_pipeline
    
    if tokenizer is None:
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        
        # Set pad token if not present
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
    if generation_pipeline is None:
        print("Loading model and creating pipeline (this may take a while)...")
        
        # Check if CUDA is available
        device = 0 if torch.cuda.is_available() else -1
        
        generation_pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device=device,
            trust_remote_code=True
        )

def load_first_example(jsonl_file):
    """Load the first example from structured_results.jsonl"""
    with open(jsonl_file, 'r') as f:
        first_line = f.readline()
        return json.loads(first_line)

def extract_thinking_section(generation_text):
    """Extract the <think>...</think> section from the generation"""
    think_match = re.search(r'<think>(.*?)</think>', generation_text, re.DOTALL)
    if think_match:
        return think_match.group(1).strip()
    return ""

def remove_changed_tags(text):
    """Remove <changed>...</changed> tags from text"""
    return re.sub(r'<changed>(.*?)</changed>', r'\1', text, flags=re.DOTALL)

def extract_up_to_analysis(text):
    """Extract everything up to the first <analysis> tag (not including it)"""
    analysis_match = re.search(r'<analysis>', text)
    if analysis_match:
        return text[:analysis_match.start()].strip()
    return text

def find_error_sentence_positions(original_thinking, error_info):
    """Find which sentence chunks contain the errors using proper parse.py chunking with token-level indexing"""
    error_positions = []
    
    # Initialize tokenizer if needed
    initialize_model()
    
    # Use proper chunking from parse.py
    thinking_content, thinking_pos = extract_section_with_positions(original_thinking, "<think>", "</think>")
    if not thinking_content:
        # If no <think> tags, use the entire text
        thinking_content = original_thinking
        thinking_pos = (0, len(original_thinking))
    
    # Split thinking into proper chunks
    chunks, chunk_ranges = split_content_with_positions(thinking_content, thinking_pos[0])
    
    # Convert character ranges to token ranges for precise tracking
    token_ranges = get_chunk_token_ranges(original_thinking, chunk_ranges, tokenizer)
    
    for error in error_info.get('errors', []):
        original_line = error.get('original', '').strip()
        position = error.get('position', 'unknown')
        
        # Find which chunk contains this original line
        for i, chunk in enumerate(chunks):
            if original_line in chunk:
                error_positions.append({
                    'chunk_index': i,
                    'chunk_text': chunk,
                    'position': position,
                    'original': original_line,
                    'changed_to': error.get('changed_to', ''),
                    'description': error.get('description', ''),
                    'char_range': chunk_ranges[i] if i < len(chunk_ranges) else (0, 0),
                    'token_range': token_ranges[i] if i < len(token_ranges) else (0, 0)
                })
                break
    
    return error_positions

def regenerate_analysis_and_confidence(partial_text, question):
    """Use transformers pipeline to regenerate analysis and confidence from partial text"""
    
    # Initialize model if not already done
    initialize_model()
    
    # Create the prompt for regeneration using the same format as the original
    user_content = f"\n\nPROBLEM: {question}\n\n"
    
    # Format as a chat template similar to the original approach
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content}
    ]
    
    # Apply chat template
    prompt_text = tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    
    # Add the partial text to continue from
    full_prompt = prompt_text + partial_text
    
    # Generate completion
    generation_params = {
        "max_new_tokens": 1000,
        "temperature": 0.0,  # Same as original sampling_params
        "do_sample": False,
        "pad_token_id": tokenizer.eos_token_id,
        "return_full_text": False  # Only return the new tokens
    }
    
    # Generate using the pipeline
    outputs = generation_pipeline(full_prompt, **generation_params)
    
    # Extract the generated text
    if isinstance(outputs, list) and len(outputs) > 0:
        generation_text = outputs[0]["generated_text"]
    else:
        generation_text = ""
    
    return generation_text

def load_all_examples(jsonl_file):
    """Load all examples from structured_results.jsonl"""
    examples = []
    with open(jsonl_file, 'r') as f:
        for line in f:
            examples.append(json.loads(line))
    return examples

def process_single_sample(sample, sample_idx, total_samples):
    """Process a single sample and return the result"""
    print(f"\n=== PROCESSING SAMPLE {sample_idx + 1}/{total_samples} (ID: {sample['id']}) ===")
    
    # Extract the original reasoning trace (from <think> section)
    original_generation = sample['generation']
    thinking_section = extract_thinking_section(original_generation)
    
    if not thinking_section:
        print(f"ERROR: Could not extract <think> section from sample {sample['id']}")
        return None
    
    print(f"Original thinking section length: {len(thinking_section)} characters")
    
    # Step 2: Use optimized inject_errors to add 3 errors to the reasoning trace
    print("Step 2: Injecting 3 errors into reasoning trace (optimized)...")
    
    try:
        # Use optimized error injection that only sends <think> content
        altered_text, error_info = inject_errors_for_sample(sample, n=3)
        print(f"Successfully injected {len(error_info.get('errors', []))} errors")
        
    except Exception as e:
        print(f"Error injecting errors for sample {sample['id']}: {e}")
        return None
    
    # Step 3: Remove <changed> tags and extract up to <analysis>
    print("Step 3: Cleaning up text and extracting partial solution...")
    cleaned_text = remove_changed_tags(altered_text)
    partial_text = extract_up_to_analysis(cleaned_text)
    
    print(f"Partial text length: {len(partial_text)} characters")
    
    # Step 4: Extract error positions from enhanced error info (now includes chunk data from parse.py)
    print("Step 4: Using chunk positions from enhanced error info...")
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
    
    print(f"Found {len(error_positions)} error positions")
    
    # Step 5: Regenerate analysis and confidence
    print("Step 5: Regenerating analysis and confidence sections...")
    try:
        completion = regenerate_analysis_and_confidence(partial_text, sample['question'])
        
        # The completion might be just the missing parts or the full response
        # Let's check if it contains the analysis and confidence tags
        if '<analysis>' in completion and '<confidence>' in completion:
            full_regenerated_text = completion
        else:
            # If not, combine partial text with completion
            full_regenerated_text = partial_text + "\n\n" + completion
        
    except Exception as e:
        print(f"Error regenerating analysis/confidence for sample {sample['id']}: {e}")
        return None
    
    # Step 6: Create new structured object
    print("Step 6: Creating new structured object...")
    
    # Parse the full regenerated text using regex (avoiding parse_model_output due to import issues)
    new_thinking_match = re.search(r'<think>(.*?)</think>', full_regenerated_text, re.DOTALL)
    new_answer_match = re.search(r'<answer>(.*?)</answer>', full_regenerated_text, re.DOTALL)
    new_analysis_match = re.search(r'<analysis>(.*?)</analysis>', full_regenerated_text, re.DOTALL)
    new_confidence_match = re.search(r'<confidence>(.*?)</confidence>', full_regenerated_text, re.DOTALL)
    
    # Extract altered thinking from cleaned text
    altered_thinking = extract_thinking_section(cleaned_text)
    new_reasoning_text = new_thinking_match.group(1).strip() if new_thinking_match else altered_thinking
    new_answer_text = new_answer_match.group(1).strip() if new_answer_match else sample['answer_text']
    new_analysis_text = new_analysis_match.group(1).strip() if new_analysis_match else ""
    new_confidence_text = new_confidence_match.group(1).strip() if new_confidence_match else ""
    
    try:
        new_confidence = float(new_confidence_text.strip())
    except (ValueError, TypeError):
        new_confidence = 0.0
    
    # Create the new structured object based on the original
    new_structured_obj = sample.copy()
    new_structured_obj.update({
        'id': f"{sample['id']}_with_errors",
        'generation': full_regenerated_text,
        'reasoning_text': new_reasoning_text,
        'answer_text': new_answer_text,
        'analysis_text': new_analysis_text,
        'confidence_text': new_confidence_text,
        'confidence': new_confidence,
        'answer_value': new_answer_text,
        'error_info': {
            'original_confidence': sample['confidence'],
            'error_positions': error_positions,
            'errors_injected': error_info.get('errors', [])
        }
    })
    
    print(f"Original confidence: {sample['confidence']}")
    print(f"New confidence: {new_confidence}")
    print(f"Confidence change: {new_confidence - sample['confidence']}")
    
    return new_structured_obj

def main(max_samples=None):
    print("INJECT ERRORS AND REGENERATE ANALYSIS/CONFIDENCE FOR ALL SAMPLES")
    
    # Step 1: Load all examples from structured_results.jsonl
    print("Step 1: Loading all examples from structured_results.jsonl...")
    all_examples = load_all_examples('/home/ubuntu/ray/confidinterp/data/structured_results.jsonl')
    
    # Limit samples if specified
    if max_samples is not None:
        all_examples = all_examples[:max_samples]
        print(f"Limited to first {max_samples} samples")
    
    total_samples = len(all_examples)
    print(f"Processing {total_samples} samples")
    
    # Initialize model once for all samples
    print("Initializing model (this may take a while)...")
    initialize_model()
    
    # Process all samples
    results = []
    successful_count = 0
    failed_count = 0
    
    for i, sample in enumerate(all_examples):
        try:
            result = process_single_sample(sample, i, total_samples)
            if result is not None:
                results.append(result)
                successful_count += 1
                print(f"✓ Successfully processed sample {i+1}/{total_samples}")
            else:
                failed_count += 1
                print(f"✗ Failed to process sample {i+1}/{total_samples}")
        except Exception as e:
            failed_count += 1
            print(f"✗ Exception processing sample {i+1}/{total_samples}: {e}")
    
    # Step 7: Save all results to new file
    print(f"\n=== SAVING RESULTS ===")
    output_file = '/home/ubuntu/ray/confidinterp/data/structured_results_with_errors.jsonl'
    
    with open(output_file, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')
    
    print(f"Successfully saved {len(results)} results to {output_file}")
    print(f"Success rate: {successful_count}/{total_samples} ({successful_count/total_samples*100:.1f}%)")
    print(f"Failed samples: {failed_count}")
    
    # Calculate overall confidence changes
    confidence_changes = []
    for result in results:
        original_conf = result['error_info']['original_confidence']
        new_conf = result['confidence']
        change = new_conf - original_conf
        confidence_changes.append(change)
    
    if confidence_changes:
        avg_change = sum(confidence_changes) / len(confidence_changes)
        print(f"Average confidence change: {avg_change:.3f}")
        print(f"Confidence increased: {sum(1 for c in confidence_changes if c > 0)}")
        print(f"Confidence decreased: {sum(1 for c in confidence_changes if c < 0)}")
        print(f"Confidence unchanged: {sum(1 for c in confidence_changes if c == 0)}")
    
    return results

if __name__ == "__main__":
    import sys
    
    # Allow command line argument for max samples (for testing)
    max_samples = None
    if len(sys.argv) > 1:
        try:
            max_samples = int(sys.argv[1])
            print(f"Processing maximum {max_samples} samples")
        except ValueError:
            print("Invalid argument. Usage: python script.py [max_samples]")
            sys.exit(1)
    
    main(max_samples)