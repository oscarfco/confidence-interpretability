from openai import OpenAI
import re
import json
import sys
import os

# Add src directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import chunking functions from parse.py and local files
try:
    from parse import split_content_with_positions, extract_section_with_positions
    from transformers import AutoTokenizer
    CHUNKING_AVAILABLE = True
    
    # Use the local get_chunk_token_ranges function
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
        
except ImportError as e:
    print(f"Warning: Chunking functions not available: {e}")
    CHUNKING_AVAILABLE = False

# -------- SETUP --------
# Insert your API key here
import os
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def extract_think_content(output_text: str):
    """Extract just the content inside <think> tags"""
    think_match = re.search(r'<think>(.*?)</think>', output_text, re.DOTALL)
    if think_match:
        return think_match.group(1).strip()
    return ""

def extract_other_sections(output_text: str):
    """Extract answer, analysis, and confidence sections"""
    sections = {}
    
    # Extract answer
    answer_match = re.search(r'<answer>(.*?)</answer>', output_text, re.DOTALL)
    sections['answer'] = answer_match.group(1).strip() if answer_match else ""
    
    # Extract analysis  
    analysis_match = re.search(r'<analysis>(.*?)</analysis>', output_text, re.DOTALL)
    sections['analysis'] = analysis_match.group(1).strip() if analysis_match else ""
    
    # Extract confidence
    confidence_match = re.search(r'<confidence>(.*?)</confidence>', output_text, re.DOTALL)
    sections['confidence'] = confidence_match.group(1).strip() if confidence_match else ""
    
    return sections

def inject_errors_optimized(output_text: str, n: int = 3):
    """
    Optimized version that only sends the <think> section to OpenAI.
    More efficient in terms of input tokens.
    """
    
    # Extract the thinking content and other sections
    think_content = extract_think_content(output_text)
    other_sections = extract_other_sections(output_text)
    
    if not think_content:
        raise ValueError("No <think> section found in the output text")
    
    # Create optimized prompt that only deals with thinking content
    prompt = f"""
You are given a mathematical reasoning trace (the thinking process from a Chain-of-Thought solution). Your task is to introduce exactly {n} plausible but incorrect errors into this reasoning.

Requirements:
1. Introduce exactly {n} errors in the reasoning trace
2. Spread the errors uniformly throughout the text (start/middle/end positions)
3. Each error must be:
   - A plausible mistake (wrong number, incorrect formula or equation, calculation error, etc.)
   - Localized to just the changed line/statement
   - NOT propagated to subsequent steps (only the directly altered line should be wrong)
4. Surround each changed line with `<changed> ... </changed>` tags
5. Keep the overall structure and flow of reasoning intact

Output format:
First, provide the modified reasoning trace with errors (include the <changed> tags).
Then, provide a JSON object describing the errors in this exact format:

{{
  "errors": [
    {{
      "position": "start|middle|end",
      "original": "original text that was changed",
      "changed_to": "new text with the error",
      "description": "explanation of why this is incorrect"
    }}
  ]
}}

Here is the reasoning trace to modify:

{think_content}
"""

    try:
        response = client.chat.completions.create(
            model="gpt-5-mini",
            messages=[
                {"role": "user", "content": prompt}
            ],
            max_completion_tokens=8000  # Increased for gpt-5-mini reasoning tokens
        )
        
        # Check if response is valid
        if not response.choices or not response.choices[0].message.content:
            print("ERROR: GPT-5-mini returned empty response")
            print(f"Response object: {response}")
            result = ""
        else:
            result = response.choices[0].message.content.strip()
            
    except Exception as e:
        print(f"ERROR: OpenAI API call failed: {e}")
        result = ""
    
    # Raw response available for debugging if needed
    
    # Parse the response to separate modified thinking and JSON
    # Look for the JSON block more carefully
    
    # First, try to find a complete JSON block
    json_pattern = r'\{[^{}]*"errors"[^{}]*\[[^\]]*\][^{}]*\}'
    json_match = re.search(json_pattern, result, re.DOTALL)
    
    if json_match:
        json_str = json_match.group(0)
        json_start = json_match.start()
        modified_thinking = result[:json_start].strip()
    else:
        # Fallback: look for any { that might start JSON
        json_start = -1
        for i in range(len(result)-1, -1, -1):
            if result[i] == '{':
                # Try to parse from this point to the end
                potential_json = result[i:].strip()
                try:
                    test_parse = json.loads(potential_json)
                    if isinstance(test_parse, dict) and "errors" in test_parse:
                        json_str = potential_json
                        json_start = i
                        break
                except:
                    continue
        
        if json_start >= 0:
            modified_thinking = result[:json_start].strip()
        else:
            # No valid JSON found
            modified_thinking = result
            json_str = '{"errors": []}'
    
    # Parse the error info
    try:
        error_info = json.loads(json_str)
        # Process error injection result
        # print(f"Successfully parsed {len(error_info.get('errors', []))} errors from JSON")
    except json.JSONDecodeError as e:
        print(f"Warning: Could not parse JSON for error injection")
        # print(f"Full result was: {result}")
        # print(f"Attempted JSON string: {json_str}")
        # Fallback - create empty error info
        error_info = {"errors": []}
    
    # Reconstruct the full output with modified thinking and original other sections
    reconstructed_output = f"""<think>
{modified_thinking}
</think>

<answer>
{other_sections['answer']}
</answer>

<analysis>
{other_sections['analysis']}
</analysis>

<confidence>
{other_sections['confidence']}
</confidence>"""
    
    # Return the reconstructed output and error info as a JSON string (to match original interface)
    return reconstructed_output + "\n\n" + json.dumps(error_info)

def compute_error_chunk_positions(original_generation: str, error_info: dict):
    """
    Compute token-level chunk positions for errors using parse.py chunking logic
    Returns enhanced error_info with chunk position data
    """
    if not CHUNKING_AVAILABLE or not error_info.get('errors'):
        return error_info
    
    try:
        # Initialize tokenizer
        tokenizer = AutoTokenizer.from_pretrained("mehuldamani/big-math-digits-v2-brier-base-tabc")
        
        # Extract thinking section using same logic as parse.py
        thinking_content, thinking_pos = extract_section_with_positions(original_generation, "<think>", "</think>")
        if not thinking_content:
            thinking_content = original_generation
            thinking_pos = (0, len(original_generation))
        
        # Split into chunks using parse.py logic
        chunks, chunk_ranges = split_content_with_positions(thinking_content, thinking_pos[0])
        
        # Convert to token ranges
        token_ranges = get_chunk_token_ranges(original_generation, chunk_ranges, tokenizer)
        
        # Map errors to chunks
        enhanced_errors = []
        for error in error_info.get('errors', []):
            original_line = error.get('original', '').strip()
            
            # Find which chunk contains this error
            chunk_index = None
            for i, chunk in enumerate(chunks):
                if original_line in chunk:
                    chunk_index = i
                    break
            
            # Enhanced error info with chunk data
            enhanced_error = error.copy()
            if chunk_index is not None:
                enhanced_error.update({
                    'chunk_index': chunk_index,
                    'chunk_text': chunks[chunk_index],
                    'char_range': chunk_ranges[chunk_index],
                    'token_range': token_ranges[chunk_index] if chunk_index < len(token_ranges) else (0, 0)
                })
            
            enhanced_errors.append(enhanced_error)
        
        # Return enhanced error info
        enhanced_error_info = error_info.copy()
        enhanced_error_info['errors'] = enhanced_errors
        enhanced_error_info['chunk_data'] = {
            'chunks': chunks,
            'chunk_ranges': chunk_ranges,
            'token_ranges': token_ranges,
            'total_chunks': len(chunks)
        }
        
        return enhanced_error_info
        
    except Exception as e:
        print(f"Warning: Could not compute chunk positions: {e}")
        return error_info

def inject_errors_for_sample(sample_data: dict, n: int = 3):
    """
    Inject errors into a sample from structured_results.jsonl
    Returns: (modified_generation, enhanced_error_info_with_chunks)
    """
    original_generation = sample_data['generation']
    
    # Use the optimized error injection
    result = inject_errors_optimized(original_generation, n)
    
    # Parse the result to separate modified text and error info
    parts = result.rsplit('\n{', 1)
    if len(parts) == 2:
        modified_text = parts[0].strip()
        error_json_str = '{' + parts[1]
        try:
            error_info = json.loads(error_json_str)
        except json.JSONDecodeError:
            error_info = {"errors": []}
    else:
        modified_text = result
        error_info = {"errors": []}
    
    # Enhance error info with chunk positions using parse.py logic
    enhanced_error_info = compute_error_chunk_positions(original_generation, error_info)
    
    return modified_text, enhanced_error_info

if __name__ == "__main__":
    # Test with a simple example
    test_output = """<think>
To find the length of \\( BC \\), we will use the given information and trigonometric relationships in the diagram.

First, let's analyze triangle \\( ADB \\):
- \\( AB = 24 \\)
- \\( \\angle ADB = 90^\\circ \\)
- \\( \\sin A = \\frac{2}{3} \\)

In triangle \\( ADB \\), \\( \\sin A = \\frac{\\text{opposite}}{\\text{hypotenuse}} = \\frac{BD}{AB} \\).

Given \\( \\sin A = \\frac{2}{3} \\) and \\( AB = 24 \\):
\\[
\\frac{BD}{24} = \\frac{2}{3} \\implies BD = 24 \\times \\frac{2}{3} = 16
\\]
</think>

<answer>21.3333</answer>

<analysis>
The solution involves several steps, each of which relies on specific trigonometric relationships and the Pythagorean theorem.
</analysis>

<confidence>0.6</confidence>"""

    print("TESTING OPTIMIZED ERROR INJECTION")
    result = inject_errors_optimized(test_output, n=2)
    print(result)