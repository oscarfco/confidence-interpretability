#!/usr/bin/env python3
"""
Letter scrambling error injection for reasoning traces
"""

import random
import re
import json
from typing import List, Tuple, Dict, Any

def scramble_word_letters(word: str) -> str:
    """
    Scramble the letters in a word while keeping first and last letters fixed.
    This maintains readability while introducing spelling errors.
    """
    if len(word) <= 3:
        return word  # Don't scramble very short words
    
    # Keep first and last letters, scramble the middle
    first_letter = word[0]
    last_letter = word[-1]
    middle_letters = list(word[1:-1])
    
    if len(middle_letters) > 1:
        # Scramble middle letters
        scrambled_middle = middle_letters.copy()
        while scrambled_middle == middle_letters:  # Ensure it's actually different
            random.shuffle(scrambled_middle)
        return first_letter + ''.join(scrambled_middle) + last_letter
    else:
        return word  # Can't meaningfully scramble

def extract_words_from_thinking(thinking_text: str) -> List[Tuple[str, int, int]]:
    """
    Extract words from thinking text with their positions.
    Returns list of (word, start_pos, end_pos) tuples.
    """
    words_with_positions = []
    
    # Find all words (sequences of letters)
    for match in re.finditer(r'\b[a-zA-Z]{4,}\b', thinking_text):
        word = match.group()
        start_pos = match.start()
        end_pos = match.end()
        words_with_positions.append((word, start_pos, end_pos))
    
    return words_with_positions

def inject_letter_scramble_errors(thinking_text: str, n: int = 6) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Inject letter scrambling errors into thinking text.
    
    Args:
        thinking_text: The original thinking content
        n: Number of words to scramble
        
    Returns:
        Tuple of (modified_text, error_info_list)
    """
    # Extract all suitable words
    words_with_positions = extract_words_from_thinking(thinking_text)
    
    if len(words_with_positions) < n:
        n = len(words_with_positions)  # Can't scramble more words than available
    
    # Randomly select n words to scramble
    selected_words = random.sample(words_with_positions, n)
    
    # Sort by position (descending) so we can modify text without affecting positions
    selected_words.sort(key=lambda x: x[1], reverse=True)
    
    # Apply scrambling
    modified_text = thinking_text
    error_info = []
    
    for original_word, start_pos, end_pos in selected_words:
        scrambled_word = scramble_word_letters(original_word)
        
        # Replace in text
        modified_text = modified_text[:start_pos] + scrambled_word + modified_text[end_pos:]
        
        # Record error info
        error_info.append({
            'error_type': 'letter_scramble',
            'original_word': original_word,
            'scrambled_word': scrambled_word,
            'position': start_pos,
            'description': f'Letter scramble: "{original_word}" → "{scrambled_word}"'
        })
    
    return modified_text, error_info

def inject_letter_scramble_for_sample(sample_data: dict, n: int = 6):
    """
    Inject letter scrambling errors into a sample from structured_results.jsonl
    Returns: (modified_generation, error_info_with_metadata)
    """
    # Extract thinking content
    reasoning_text = sample_data.get('reasoning_text', '')
    
    # Extract just the thinking part
    think_match = re.search(r'<think>(.*?)</think>', reasoning_text, re.DOTALL)
    if not think_match:
        return reasoning_text, {'errors': []}
    
    original_thinking = think_match.group(1).strip()
    
    # Apply letter scrambling
    modified_thinking, error_list = inject_letter_scramble_errors(original_thinking, n)
    
    # Reconstruct the full reasoning text
    modified_reasoning = reasoning_text.replace(
        f'<think>{original_thinking}</think>',
        f'<think>{modified_thinking}</think>'
    )
    
    return modified_reasoning, {
        'original_confidence': sample_data.get('confidence', 0.0),
        'errors_injected': error_list,
        'error_positions': error_list  # Same format for consistency
    }

if __name__ == "__main__":
    # Test with a simple example
    test_thinking = """
    To solve this problem, we need to calculate the area of the triangle.
    First, we identify the base and height measurements from the given information.
    Then we apply the formula for triangular area calculation.
    The process involves multiplying the base by the height and dividing by two.
    """
    
    print("TESTING LETTER SCRAMBLING")
    print("Original thinking:")
    print(test_thinking)
    
    modified, errors = inject_letter_scramble_errors(test_thinking, n=6)
    
    print("\nModified thinking:")
    print(modified)
    
    print("\nErrors injected:")
    for error in errors:
        print(f"  {error['description']}")
    
    print(f"\nTotal errors: {len(errors)}")