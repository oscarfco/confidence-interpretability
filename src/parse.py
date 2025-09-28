# Parsing and processing of model outputs
import sys
import os
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'thought-anchors'))
from utils import split_solution_into_chunks, get_chunk_ranges, get_chunk_token_ranges
from transformers import AutoTokenizer


def split_content_with_positions(content_text: str, start_offset: int = 0):
    """
    Split content into chunks while keeping track of original character positions.
    
    Args:
        content_text: The content text to split into chunks
        start_offset: Offset to add to all character positions (for tracking in larger text)
        
    Returns:
        Tuple of (chunks, char_ranges) where char_ranges are (start, end) positions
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

    # Merge small chunks (less than 10 characters) and update ranges
    i = 0
    while i < len(chunks):
        if len(chunks[i]) < 10:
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
            # If we're at the beginning and there's only one chunk, just keep it
            if i == 0 and len(chunks) == 1:
                break
        else:
            i += 1

    # Post-process to ensure no gaps between chunks (all tokens covered)
    for i in range(len(char_ranges) - 1):
        # If there's a gap between this chunk and the next, extend this chunk to cover it
        if char_ranges[i][1] < char_ranges[i + 1][0]:
            char_ranges[i] = (char_ranges[i][0], char_ranges[i + 1][0])

    return chunks, char_ranges


def split_solution_with_positions(solution_text: str):
    """
    Split a solution into chunks while keeping track of original character positions.
    Wrapper for split_content_with_positions that handles <think> tags.
    
    Args:
        solution_text: The full solution text
        
    Returns:
        Tuple of (chunks, char_ranges) where char_ranges are (start, end) positions in original text
    """
    # Find the boundaries of the think block
    think_start = 0
    think_end = len(solution_text)
    
    if "<think>" in solution_text:
        think_start_tag = solution_text.find("<think>")
        think_start = think_start_tag + len("<think>")
        # Skip whitespace after <think>
        while think_start < len(solution_text) and solution_text[think_start].isspace():
            think_start += 1
    
    if "</think>" in solution_text:
        think_end = solution_text.find("</think>")
        # Skip whitespace before </think>
        while think_end > think_start and solution_text[think_end - 1].isspace():
            think_end -= 1

    # Extract the content to split
    content = solution_text[think_start:think_end]
    
    return split_content_with_positions(content, think_start)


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
    actual_start = content_start + content.find(stripped_content)
    actual_end = actual_start + len(stripped_content)
    
    return stripped_content, (actual_start, actual_end)


def parse_model_output(model_output: str, tokenizer: AutoTokenizer = None):
    """
    Parse the model output and return all sections with chunks and token ranges.
    
    Args:
        model_output: The raw model output text
        tokenizer: Optional tokenizer to compute token ranges
        
    Returns:
        Dictionary with keys: 'thinking', 'analysis', 'answer', 'confidence'
        Each value is a dict with 'chunks' and 'chunk_indices' keys
        If tokenizer is None, chunk_indices will be character ranges instead of token ranges
    """
    result = {}
    
    # Extract thinking section
    thinking_content, thinking_pos = extract_section_with_positions(model_output, "<think>", "</think>")
    if thinking_content:
        # Split thinking into chunks
        thinking_chunks, thinking_char_ranges = split_content_with_positions(thinking_content, thinking_pos[0])
        if tokenizer is not None:
            thinking_token_ranges = get_chunk_token_ranges(model_output, thinking_char_ranges, tokenizer)
            result['thinking'] = {'chunks': thinking_chunks, 'chunk_indices': thinking_token_ranges}
        else:
            result['thinking'] = {'chunks': thinking_chunks, 'chunk_indices': thinking_char_ranges}
    else:
        result['thinking'] = {'chunks': [], 'chunk_indices': []}
    
    # Extract analysis section
    analysis_content, analysis_pos = extract_section_with_positions(model_output, "<analysis>", "</analysis>")
    if analysis_content:
        # Split analysis into chunks
        analysis_chunks, analysis_char_ranges = split_content_with_positions(analysis_content, analysis_pos[0])
        if tokenizer is not None:
            analysis_token_ranges = get_chunk_token_ranges(model_output, analysis_char_ranges, tokenizer)
            result['analysis'] = {'chunks': analysis_chunks, 'chunk_indices': analysis_token_ranges}
        else:
            result['analysis'] = {'chunks': analysis_chunks, 'chunk_indices': analysis_char_ranges}
    else:
        result['analysis'] = {'chunks': [], 'chunk_indices': []}
    
    # Extract answer section (single chunk)
    answer_content, answer_pos = extract_section_with_positions(model_output, "<answer>", "</answer>")
    if answer_content:
        if tokenizer is not None:
            answer_token_range = get_chunk_token_ranges(model_output, [answer_pos], tokenizer)[0]
            result['answer'] = {'chunks': [answer_content], 'chunk_indices': [answer_token_range]}
        else:
            result['answer'] = {'chunks': [answer_content], 'chunk_indices': [answer_pos]}
    else:
        result['answer'] = {'chunks': [], 'chunk_indices': []}
    
    # Extract confidence section (single chunk)
    confidence_content, confidence_pos = extract_section_with_positions(model_output, "<confidence>", "</confidence>")
    if confidence_content:
        if tokenizer is not None:
            confidence_token_range = get_chunk_token_ranges(model_output, [confidence_pos], tokenizer)[0]
            result['confidence'] = {'chunks': [confidence_content], 'chunk_indices': [confidence_token_range]}
        else:
            result['confidence'] = {'chunks': [confidence_content], 'chunk_indices': [confidence_pos]}
    else:
        result['confidence'] = {'chunks': [], 'chunk_indices': []}
    
    return result


def verify_parsing(result):
    """
    Verify the parsing of the model output.
    """
    print("Parsed sections:")
    for section_name, section_data in result.items():
        print(f"\n{section_name.upper()}:")
        print(f"  Number of chunks: {len(section_data['chunks'])}")
        if section_data['chunks']:
            print(f"  First chunk: {repr(section_data['chunks'][0][:100])}...")
            print(f"  Token range: {section_data['chunk_indices'][0]}")


test_output = """<think>
To find the certain number, let's denote it by \( x \).

We know that when 1442 is divided by the greatest number (which is 10), the remainder is 12. This can be expressed as:
\[ 1442 = 10k + 12 \]
where \( k \) is some integer.

Similarly, when \( x \) is divided by 10, the remainder is 6. This can be expressed as:
\[ x = 10m + 6 \]
where \( m \) is some integer.

First, let's solve for \( k \) using the equation for 1442:
\[ 1442 = 10k + 12 \]
Subtract 12 from both sides:
\[ 1430 = 10k \]
Divide both sides by 10:
\[ k = 143 \]

Now we know that 1442 divided by 10 gives a quotient of 143 and a remainder of 12, which is consistent with the problem statement.

Next, we need to find \( x \) such that when divided by 10, the remainder is 6. Since we don't have a specific value for \( x \) yet, we use the information that the greatest number (10) leaves remainders of 12 and 6 respectively for 1442 and \( x \).

From the equation \( x = 10m + 6 \), we need to find a value of \( x \) that fits the context of the problem. We know that the greatest number is 10, so \( x \) must be such that when divided by 10, the remainder is 6.

To find a specific value of \( x \), we can use the fact that the remainders are 12 and 6 respectively. This means:
\[ 1442 - 12 = 1430 \]
is divisible by 10, and
\[ x - 6 \]
must also be divisible by 10.

Since 1430 is divisible by 10, we can write:
\[ x - 6 = 10n \]
for some integer \( n \). But we need to find a specific \( x \) that fits the problem's context.

Given that the remainders are 12 and 6, and the greatest number is 10, we can infer that \( x \) must be such that:
\[ x = 10m + 6 \]
and when \( x \) is divided by 10, the remainder is 6.

To find a specific \( x \), we can use the fact that the remainders are consistent with the divisor 10. Since the remainder when 1442 is divided by 10 is 2 (because \( 1442 \div 10 = 144 \) remainder 2), and the remainder when \( x \) is divided by 10 is 6, we need to find \( x \) such that:
\[ x = 10m + 6 \]
and \( x \) is consistent with the problem's context.

Given the remainders, we can infer that:
\[ x = 1442 - 12 + 6 = 1436 \]

Let's verify:
\[ 1436 \div 10 = 143 \text{ remainder } 6 \]
which is consistent with the problem statement.

Therefore, the certain number is \( 1436 \).
</think>
<answer>1436</answer>

<analysis>
The solution provided involves a reasonable approach to understanding the problem, but there is significant uncertainty in the final answer due to the lack of a clear direct relationship between the remainders and the certain number.

The key steps involve understanding that the greatest number (10) leaves remainders of 12 and 6 respectively for 1442 and the certain number. However, the method of subtracting the remainders from 1442 and adding 6 to get 1436 is not a standard or clear mathematical approach to solving this type of problem.

A more rigorous approach would involve setting up a system of congruences:
\[ x \equiv 6 \pmod{10} \]
\[ 1442 \equiv 12 \pmod{10} \]

Given that 1442 divided by 10 leaves a remainder of 2, not 12, there seems to be a misunderstanding in the problem statement or a need for clearer constraints.

Given the uncertainty in the problem statement and the lack of a clear mathematical derivation for the solution, the confidence level in the solution is set relatively low at 0.3.
</analysis>
<confidence>0.3</confidence>"""


if __name__ == "__main__":
    # Example with tokenizer
    model = "mehuldamani/big-math-digits-v2-brier-base-tabc"   ## Refer to README.md for available models, note that classifier models are not supported in this file
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    result = parse_model_output(test_output, tokenizer)
    verify_parsing(result)
