#!/usr/bin/env python3
"""
Inject spelling, punctuation, and grammar errors into reasoning traces while preserving logical flow
"""

import json
import re
import os
from openai import OpenAI

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def inject_spelling_grammar_errors(content, n=10):
    """
    Inject n spelling, punctuation, and grammar errors into the content while preserving logical flow.
    
    Args:
        content (str): The original content (should be just the <think> section)
        n (int): Number of errors to inject
    
    Returns:
        tuple: (modified_content, error_descriptions)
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

{content}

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
            print("ERROR: GPT-4o-mini returned empty response")
            return content, []
        
        modified_content = response.choices[0].message.content.strip()
        
        # Extract error descriptions by analyzing the <changed> tags
        error_descriptions = extract_error_descriptions(content, modified_content)
        
        print(f"Successfully injected {len(error_descriptions)} spelling/grammar errors")
        return modified_content, error_descriptions
        
    except Exception as e:
        print(f"Error in spelling/grammar injection: {str(e)}")
        return content, []

def extract_error_descriptions(original, modified):
    """Extract descriptions of the errors made by comparing original and modified text"""
    
    # Find all <changed>...</changed> tags
    changed_pattern = r'<changed>(.*?)</changed>'
    changed_matches = re.findall(changed_pattern, modified)
    
    error_descriptions = []
    
    # For each changed item, try to find what it replaced
    modified_copy = modified
    for i, changed_text in enumerate(changed_matches):
        # Remove the tags to get the text context
        context_before = modified_copy[:modified_copy.find('<changed>')]
        context_after = modified_copy[modified_copy.find('</changed>') + len('</changed>'):]
        
        # Try to find the original text that was replaced
        # This is a simplified approach - we could make it more sophisticated
        error_descriptions.append({
            'error_type': 'spelling/grammar',
            'changed_to': changed_text,
            'description': f"Text changed to '{changed_text}' (spelling/grammar error #{i+1})"
        })
        
        # Move to next occurrence
        modified_copy = modified_copy[modified_copy.find('</changed>') + len('</changed>'):]
    
    return error_descriptions

def test_on_example():
    """Test the spelling/grammar error injection on an example"""
    
    # Load a sample from the original dataset
    with open('data/structured_results.jsonl', 'r') as f:
        sample = json.loads(f.readline())
    
    print("🧪 TESTING SPELLING/GRAMMAR ERROR INJECTION")
    print("=" * 80)
    print(f"Sample ID: {sample['id']}")
    print(f"Question: {sample['question'][:100]}...")
    print()
    
    # Extract just the thinking content for processing
    full_reasoning = sample['reasoning_text']
    
    # Extract the <think> section if it exists, otherwise use the full reasoning
    think_match = re.search(r'<think>(.*?)</think>', full_reasoning, re.DOTALL)
    if think_match:
        thinking_content = think_match.group(1).strip()
    else:
        # If no <think> tags, use the full reasoning text
        thinking_content = full_reasoning
    
    print("📝 ORIGINAL THINKING CONTENT:")
    print("-" * 40)
    print(thinking_content[:500] + "..." if len(thinking_content) > 500 else thinking_content)
    print()
    
    # Inject spelling/grammar errors
    print("🔄 INJECTING 10 SPELLING/GRAMMAR ERRORS...")
    modified_content, error_descriptions = inject_spelling_grammar_errors(thinking_content, n=10)
    print()
    
    print("✏️ MODIFIED CONTENT WITH ERRORS:")
    print("-" * 40)
    print(modified_content[:1200] + "..." if len(modified_content) > 1200 else modified_content)
    print()
    
    print(f"ERROR DESCRIPTIONS:")
    print("-" * 40)
    for i, error in enumerate(error_descriptions, 1):
        print(f"{i}. {error['description']}")
    print()
    
    print(f"VERIFICATION:")
    print(f"Requested errors: 10")
    print(f"Detected changes: {len(error_descriptions)}")
    print(f"Mathematical content preserved: {verify_math_preserved(thinking_content, modified_content)}")
    
    return modified_content, error_descriptions

def verify_math_preserved(original, modified):
    """Basic verification that mathematical content is preserved"""
    
    # Remove <changed> tags for comparison
    cleaned_modified = re.sub(r'<changed>(.*?)</changed>', r'\1', modified)
    
    # Extract mathematical symbols and numbers
    math_pattern = r'[\d\+\-\*/\=\(\)\[\]\{\}\^\$\\]+'
    
    original_math = re.findall(math_pattern, original)
    modified_math = re.findall(math_pattern, cleaned_modified)
    
    # Basic check - this could be more sophisticated
    return len(original_math) == len(modified_math)

if __name__ == "__main__":
    # Ensure we're in the right directory
    import os
    if not os.path.exists('data/structured_results.jsonl'):
        print(f"Error: Please run this script from the confidinterp directory")
        exit(1)
    
    # Test the injection
    modified_content, errors = test_on_example()
    
    print(f"\n Test complete! Generated {len(errors)} spelling/grammar errors.")
    print("Review the output above. If approved, this can be integrated into the full pipeline.")