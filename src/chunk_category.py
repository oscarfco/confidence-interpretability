#!/usr/bin/env python3
"""
Chunk categorization script for structured_results.jsonl
Adds function tags to reasoning and analysis sentence spans using OpenAI API.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Any
from openai import OpenAI
from tqdm import tqdm
import time

# Set up OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# DAG Prompt for chunk categorization
DAG_PROMPT = """
You are an expert in interpreting how language models solve math problems using multi-step reasoning. Your task is to analyze a Chain-of-Thought (CoT) reasoning trace, broken into discrete text chunks, and label each chunk with:

1. **function_tags**: One or more labels that describe what this chunk is *doing* functionally in the reasoning process.

2. **depends_on**: A list of earlier chunk indices that this chunk directly depends on — meaning it uses information, results, or logic introduced in those earlier chunks.

This annotation will be used to build a dependency graph and perform causal analysis, so please be precise and conservative: only mark a chunk as dependent on another if its reasoning clearly uses a previous step's result or idea.

---

### Function Tags (you may assign multiple per chunk if appropriate):

1. `problem_setup`: 
    Parsing or rephrasing the problem (initial reading or comprehension).
    
2. `plan_generation`: 
    Stating or deciding on a plan of action (often meta-reasoning).
    
3. `fact_retrieval`: 
    Recalling facts, formulas, problem details (without immediate computation).
    
4. `active_computation`: 
    Performing algebra, calculations, manipulations toward the answer.
    
5. `result_consolidation`: 
    Aggregating intermediate results, summarizing, or preparing final answer.
    
6. `uncertainty_management`: 
    Expressing confusion, re-evaluating, proposing alternative plans (includes backtracking).
    
7. `final_answer_emission`: 
    Explicit statement of the final boxed answer or earlier chunks that contain the final answer.
    
8. `self_checking`: 
    Verifying previous steps, Pythagorean checking, re-confirmations.

9. `unknown`: 
    Use only if the chunk does not fit any of the above tags or is purely stylistic or semantic.

---

### depends_on Instructions:

For each chunk, include a list of earlier chunk indices that the reasoning in this chunk *uses*. For example:
- If Chunk 9 performs a computation based on a plan in Chunk 4 and a recalled rule in Chunk 5, then `depends_on: [4, 5]`
- If Chunk 24 plugs in a final answer to verify correctness from Chunk 23, then `depends_on: [23]`
- If there's no clear dependency (e.g. a general plan or recall), use an empty list: `[]`
- If Chunk 13 performs a computation based on information in Chunk 11, which in turn uses information from Chunk 7, then `depends_on: [11, 7]`

Important Notes:
- Make sure to include all dependencies for each chunk. 
- Include both long-range and short-range dependencies.
- Do NOT forget about long-range dependencies. 
- Try to be as comprehensive as possible.
- Make sure there is always a path from earlier chunks (e.g. problem_setup and/or active_computation) to the final answer.

---

### Output Format:

Return a single dictionary with one entry per chunk, where each entry has:
- the chunk index (as the key, converted to a string),
- a dictionary with:
    - `"function_tags"`: list of tag strings
    - `"depends_on"`: list of chunk indices, converted to strings

Here's the expected format:

```language=json
{{
    "0": {{
    "function_tags": ["plan_generation"],
    "depends_on": []
    }},
    "1": {{
    "function_tags": ["fact_retrieval"],
    "depends_on": []
    }},
    "2": {{
    "function_tags": ["active_computation"],
    "depends_on": ["0", "1"]
    }},
    "3": {{
    "function_tags": ["self_checking"],
    "depends_on": ["2"]
    }},
    "4": {{
    "function_tags": ["final_answer_emission"],
    "depends_on": ["2"]
    }}
}}
```

Here is the math problem:

[PROBLEM]
{problem_text}

Here is the full Chain of Thought, broken into chunks:

[CHUNKS]
{full_chunked_text}

Now label each chunk with function tags and dependencies.
"""

def categorize_sentences(problem_text: str, sentences: List[str]) -> Dict[str, Dict]:
    """
    Categorize a list of sentences using OpenAI API.
    
    Args:
        problem_text: The original math problem
        sentences: List of sentences to categorize
        
    Returns:
        Dictionary mapping sentence indices to their categorization
    """
    if not sentences:
        return {}
    
    # Create the full chunked text with indices
    full_chunked_text = ""
    for i, sentence in enumerate(sentences):
        full_chunked_text += f"Chunk {i}:\n{sentence}\n\n"
    
    # Format the prompt
    formatted_prompt = DAG_PROMPT.format(
        problem_text=problem_text, 
        full_chunked_text=full_chunked_text
    )
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": formatted_prompt}],
                temperature=0.0,
                response_format={"type": "json_object"}
            )
            
            result = json.loads(response.choices[0].message.content)
            return result
            
        except Exception as e:
            print(f"Error categorizing sentences (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
            else:
                print(f"Failed to categorize sentences after {max_retries} attempts")
                # Return empty categorization for all sentences
                return {str(i): {"function_tags": ["unknown"], "depends_on": []} for i in range(len(sentences))}

def extract_sentences_from_spans(spans: List[Dict]) -> List[str]:
    """Extract sentence text from sentence spans."""
    return [span["sentence"] for span in spans]

def process_structured_results(input_file: str, output_file: str):
    """
    Process structured_results.jsonl and add sentence categorizations.
    
    Args:
        input_file: Path to input structured_results.jsonl
        output_file: Path to output file with categorizations
    """
    print(f"Loading data from {input_file}")
    
    # Load all entries
    entries = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            entries.append(json.loads(line.strip()))
    
    print(f"Processing {len(entries)} entries...")
    
    # Process each entry
    processed_entries = []
    
    for i, entry in enumerate(tqdm(entries, desc="Processing entries")):
        try:
            # Get the problem text
            problem_text = entry.get("question", "")
            
            # Extract reasoning sentences
            reasoning_spans = entry.get("reasoning_sentence_spans", [])
            reasoning_sentences = extract_sentences_from_spans(reasoning_spans)
            
            # Extract analysis sentences  
            analysis_spans = entry.get("analysis_sentence_spans", [])
            analysis_sentences = extract_sentences_from_spans(analysis_spans)
            
            # Categorize reasoning sentences
            reasoning_categories = {}
            if reasoning_sentences:
                print(f"Categorizing {len(reasoning_sentences)} reasoning sentences for entry {i+1}")
                reasoning_categories = categorize_sentences(problem_text, reasoning_sentences)
            
            # Categorize analysis sentences
            analysis_categories = {}
            if analysis_sentences:
                print(f"Categorizing {len(analysis_sentences)} analysis sentences for entry {i+1}")
                analysis_categories = categorize_sentences(problem_text, analysis_sentences)
            
            # Add categorizations to the original entry
            processed_entry = entry.copy()
            
            # Add reasoning categorizations
            if reasoning_spans:
                for j, span in enumerate(reasoning_spans):
                    span_key = str(j)
                    if span_key in reasoning_categories:
                        span["function_tags"] = reasoning_categories[span_key].get("function_tags", ["unknown"])
                        span["depends_on"] = reasoning_categories[span_key].get("depends_on", [])
                    else:
                        span["function_tags"] = ["unknown"]
                        span["depends_on"] = []
                
                processed_entry["reasoning_sentence_spans"] = reasoning_spans
            
            # Add analysis categorizations
            if analysis_spans:
                for j, span in enumerate(analysis_spans):
                    span_key = str(j)
                    if span_key in analysis_categories:
                        span["function_tags"] = analysis_categories[span_key].get("function_tags", ["unknown"])
                        span["depends_on"] = analysis_categories[span_key].get("depends_on", [])
                    else:
                        span["function_tags"] = ["unknown"]
                        span["depends_on"] = []
                
                processed_entry["analysis_sentence_spans"] = analysis_spans
            
            processed_entries.append(processed_entry)
            
            # Add a small delay to avoid rate limiting
            time.sleep(0.1)
            
        except Exception as e:
            print(f"Error processing entry {i}: {e}")
            # Add the entry without categorizations
            processed_entries.append(entry)
    
    # Save processed entries
    print(f"Saving results to {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        for entry in processed_entries:
            f.write(json.dumps(entry) + '\n')
    
    print(f"Processing complete! Saved {len(processed_entries)} entries to {output_file}")

def main():
    # File paths
    input_file = "/home/ubuntu/ray/confidinterp/data/structured_results.jsonl"
    output_file = "/home/ubuntu/ray/confidinterp/data/structured_results_categorized.jsonl"
    
    # Check if input file exists
    if not Path(input_file).exists():
        print(f"Error: Input file {input_file} not found!")
        return
    
    # Process the data
    process_structured_results(input_file, output_file)

if __name__ == "__main__":
    main()