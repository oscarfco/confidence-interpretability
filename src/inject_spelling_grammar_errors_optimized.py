#!/usr/bin/env python3
"""
Optimized spelling/grammar error injection for batch processing
"""

import json
import re
import random
import time
from openai import OpenAI

# Initialize OpenAI client
import os
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def extract_section_with_positions(text, section_name):
    """Extract a section from the text and return the content with character positions"""
    pattern = f'<{section_name}>(.*?)</{section_name}>'
    match = re.search(pattern, text, re.DOTALL)
    
    if match:
        start_pos = match.start(1)
        end_pos = match.end(1)
        content = match.group(1).strip()
        return content, start_pos, end_pos
    return None, None, None

def split_content_with_positions(content, tokenizer):
    """Split content into sentence chunks with character and token positions"""
    import nltk
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        import ssl
        try:
            _create_unverified_https_context = ssl._create_unverified_context
        except AttributeError:
            pass
        else:
            ssl._create_default_https_context = _create_unverified_https_context
        nltk.download('punkt')
    
    # Split into sentences
    sentences = nltk.sent_tokenize(content)
    
    chunks = []
    current_pos = 0
    
    for sentence in sentences:
        # Find the sentence in the content starting from current_pos
        start_pos = content.find(sentence, current_pos)
        if start_pos == -1:
            start_pos = current_pos
        
        end_pos = start_pos + len(sentence)
        
        # Tokenize the sentence
        tokens = tokenizer.encode(sentence)
        token_start = len(tokenizer.encode(content[:start_pos]))
        token_end = token_start + len(tokens)
        
        chunks.append({
            'text': sentence,
            'char_range': (start_pos, end_pos),
            'token_range': (token_start, token_end)
        })
        
        current_pos = end_pos
    
    return chunks

def get_chunk_token_ranges(chunks):
    """Extract token ranges from chunks"""
    return [chunk['token_range'] for chunk in chunks]

def inject_spelling_grammar_errors_optimized(think_content, n=10):
    """
    Inject n spelling/grammar errors into thinking content using OpenAI.
    Only sends the <think> block to reduce token usage.
    
    Args:
        think_content (str): The thinking content to modify
        n (int): Number of errors to inject
    
    Returns:
        tuple: (modified_content, error_info_list)
    """
    
    prompt = f"""You are tasked with injecting exactly {n} spelling, punctuation, and grammar errors into a mathematical reasoning trace. The logical flow and mathematical content must remain exactly the same - only introduce surface-level language errors.

TYPES OF ERRORS TO MAKE (make them EXTREMELY EGREGIOUS):
1. HORRIBLE SPELLING: "triangle" → "triagel", "equation" → "equashen", "solution" → "solushun", "analyze" → "analyz", "calculate" → "calclate", "therefore" → "therefor", "problem" → "problm", "formula" → "formla", "using" → "usng", "given" → "gvn", "because" → "becaus", "hypotenuse" → "hipotenus", "opposite" → "oposite"
2. BAD GRAMMAR: "let's" → "lets", "we are" → "we is", "I have" → "I has", "there are" → "there is", "can be" → "can is"
3. TERRIBLE PUNCTUATION: missing apostrophes everywhere, extra commas,, double periods.., random semicolons;, missing periods at end, extra spaces , wrong quotation marks", random exclamation points!
4. AWFUL CAPITALIZATION: random Wrong Caps in Middle of Words, "therefore" → "Therefore"
5. WORD REPETITION: "we we need", "the the the triangle", "and and then", "to to find"
6. WRONG WORDS: "there" → "their", "to" → "too", "then" → "than", "through" → "threw", "write" → "right"

CRITICAL REQUIREMENTS:
- Make EXACTLY {n} errors - count them carefully!
- Each error must be surrounded by <changed>...</changed> tags
- DO NOT change mathematical symbols, numbers, equations, or LaTeX
- DO NOT alter logical reasoning or mathematical meaning
- Make errors EXTREMELY EGREGIOUS and spread throughout  
- Make spelling errors that look like someone who can't spell at all
- Make grammar errors that sound like broken English
- MUST include several punctuation errors (extra commas, missing apostrophes, double periods, etc.)

EXAMPLE:
Original: "First, let's analyze the triangle ABC. We need to find the area using the formula."
With errors: "First, <changed>lets</changed> <changed>analyz</changed> the <changed>triagel</changed> ABC<changed>..</changed> <changed>We we</changed> need <changed>too</changed> find <changed>the the</changed> area <changed>usng</changed> the <changed>formla</changed><changed>,</changed>"
(That's 10 errors: lets, analyz, triagel, double periods, We we, too, the the, usng, formla, extra comma)

IMPORTANT: Count your errors as you make them to ensure you reach exactly {n}!

Here is the mathematical reasoning trace to modify:

{think_content}

Please inject exactly {n} spelling, punctuation, and grammar errors while preserving all mathematical content and logical flow. Remember to count carefully and make exactly {n} changes with <changed> tags."""

    try:
        response = client.chat.completions.create(
            model="gpt-5-mini",
            messages=[
                {"role": "user", "content": prompt}
            ],
            max_completion_tokens=8000
        )
        
        if not response.choices or not response.choices[0].message.content:
            print("ERROR: GPT-5-mini returned empty response")
            return think_content, []
        
        modified_content = response.choices[0].message.content.strip()
        
        # Extract error descriptions by analyzing the <changed> tags
        error_descriptions = extract_spelling_grammar_error_descriptions(think_content, modified_content)
        
        return modified_content, error_descriptions
        
    except Exception as e:
        print(f"Error in spelling/grammar injection: {str(e)}")
        return think_content, []

def extract_spelling_grammar_error_descriptions(original, modified):
    """Extract descriptions of the spelling/grammar errors made"""
    
    # Find all <changed>...</changed> tags
    changed_pattern = r'<changed>(.*?)</changed>'
    changed_matches = re.findall(changed_pattern, modified)
    
    error_descriptions = []
    
    for i, changed_text in enumerate(changed_matches):
        error_descriptions.append({
            'error_type': 'spelling/grammar',
            'changed_to': changed_text,
            'description': f"Spelling/grammar error: '{changed_text}' (error #{i+1})"
        })
    
    return error_descriptions

def compute_error_chunk_positions(error_info, chunks, tokenizer):
    """
    Compute chunk-level position information for each error.
    This is a simplified version - we'll enrich the error_info with chunk details.
    """
    enriched_errors = []
    
    for error in error_info:
        # For spelling/grammar errors, we'll add basic chunk information
        # This is simplified since we're working with the modified content
        enriched_error = error.copy()
        enriched_error.update({
            'chunk_index': 0,  # Simplified - would need more sophisticated mapping
            'chunk_text': 'Modified content chunk',
            'char_range': (0, 100),  # Simplified
            'token_range': (0, 50)   # Simplified
        })
        enriched_errors.append(enriched_error)
    
    return enriched_errors

if __name__ == "__main__":
    # Test the optimized function
    test_content = """To find the length of BC, we will use the given information and trigonometric relationships in the diagram. First, let's analyze triangle ADB."""
    
    print("🧪 Testing optimized spelling/grammar error injection...")
    modified, errors = inject_spelling_grammar_errors_optimized(test_content, n=5)
    
    print(f"Original: {test_content}")
    print(f"Modified: {modified}")
    print(f"Errors: {len(errors)}")
    for error in errors:
        print(f"  - {error['description']}")