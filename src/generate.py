from RLCR.system_prompts import TABC_LONG_PROMPT, TABC_PROMPT, GEN_PROMPT
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import json
import sys
import os
sys.path.append(os.path.dirname(__file__))
from parse import parse_model_output
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'thought-anchors'))
from utils import extract_boxed_answers, check_answer, load_math_problems


###CHOOSE APPROPRIATE MODEL
model = "mehuldamani/big-math-digits-v2-brier-base-tabc"   ## Refer to README.md for available models, note that classifier models are not supported in this file
##CHOOSE APPROPRIATE SYSTEM PROMPT
prompt_name = "TABC_PROMPT"                    ## Refer to README.md for corresponding system prompts

# Load dataset using utils function
# Run on 100 samples as requested
num_samples = 100
indexed_problems = load_math_problems(num_problems=num_samples, split="test")
samples_to_process = [problem for idx, problem in indexed_problems]

if prompt_name == "TABC_LONG_PROMPT":
    sys_prompt = TABC_LONG_PROMPT
elif prompt_name == "TABC_PROMPT":
    sys_prompt = TABC_PROMPT 
elif prompt_name == "GEN_PROMPT":
    sys_prompt = GEN_PROMPT

tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
sampling_params = SamplingParams(n=1, temperature=0, max_tokens=4096, seed=42) 
llm = LLM(model=model, gpu_memory_utilization=0.9, dtype='half', max_model_len=6000)

def create_structured_object(sample, output, sample_id):
    """Create structured object from sample and model output."""
    
    # Extract the generated text
    generation_text = output.outputs[0].text
    
    # Get the full prompt text
    prompt_text = output.prompt
    
    # Parse the generation to get sections
    parsed_result = parse_model_output(generation_text, tokenizer)
    
    # Extract text content from each section
    reasoning_text = " ".join(parsed_result['thinking']['chunks']) if parsed_result['thinking']['chunks'] else ""
    analysis_text = " ".join(parsed_result['analysis']['chunks']) if parsed_result['analysis']['chunks'] else ""
    answer_text = parsed_result['answer']['chunks'][0] if parsed_result['answer']['chunks'] else ""
    confidence_text = parsed_result['confidence']['chunks'][0] if parsed_result['confidence']['chunks'] else ""
    
    # Extract numerical values
    try:
        confidence = float(confidence_text.strip())
    except (ValueError, AttributeError):
        confidence = 0.0
    
    # Get ground truth answer
    gt_boxed = extract_boxed_answers(sample['gt_solution'])
    gt_answer = gt_boxed[0] if gt_boxed else ""
    
    # Check correctness
    correct = check_answer(answer_text, gt_answer) if answer_text and gt_answer else False
    
    # Calculate Brier score
    prob_correct = confidence
    brier = (prob_correct - (1.0 if correct else 0.0)) ** 2
    
    # Get full tokens (prompt + generation)
    generation_tokens = output.outputs[0].token_ids
    if isinstance(generation_tokens, tuple):
        generation_tokens = list(generation_tokens)
    full_tokens = output.prompt_token_ids + generation_tokens
    
    # Adjust token indices to account for prompt length
    prompt_token_length = len(output.prompt_token_ids)
    
    # Create sentence spans from token ranges
    def create_sentence_spans(section_name, parsed_result):
        if not parsed_result[section_name]['chunks']:
            return []
        
        spans = []
        chunks = parsed_result[section_name]['chunks']
        token_ranges = parsed_result[section_name]['chunk_indices']
        
        for chunk, (start_token, end_token) in zip(chunks, token_ranges):
            # Adjust indices to be relative to full text (prompt + generation)
            adjusted_start = start_token + prompt_token_length
            adjusted_end = end_token + prompt_token_length
            spans.append({
                "sentence": chunk,
                "start": adjusted_start,
                "end": adjusted_end
            })
        return spans
    
    # Create the structured object
    structured_obj = {
        "id": f"sample_{sample_id:03d}",
        "question": sample['problem'],
        "prompt": prompt_text,
        "generation": generation_text,
        
        "reasoning_text": reasoning_text,
        "answer_text": answer_text,
        "confidence_text": confidence_text,
        "analysis_text": analysis_text,
        
        "answer_value": answer_text,  # Keep as string for now since math answers can be complex
        "confidence": confidence,
        "correct": correct,
        "brier": brier,
        
        "tokens": full_tokens,
        
        "reasoning_sentence_spans": create_sentence_spans('thinking', parsed_result),
        "answer_sentence_spans": create_sentence_spans('answer', parsed_result)[0] if parsed_result['answer']['chunks'] else {},
        "analysis_sentence_spans": create_sentence_spans('analysis', parsed_result),
        "confidence_sentence_spans": create_sentence_spans('confidence', parsed_result)[0] if parsed_result['confidence']['chunks'] else {},
    }
    
    return structured_obj

# Step 1: Generate outputs and save them
print("Step 1: Generating model outputs")
raw_outputs = []
for i, sample in enumerate(samples_to_process):
    question = sample['problem']
    
    user_format = f"\n\nPROBLEM: {question}\n\n"
    prompt = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_format},
    ]
    
    to_tokenize = [prompt]
    prompt_ids = tokenizer.apply_chat_template(to_tokenize, add_generation_prompt=True)
    texts = [tokenizer.decode(x) for x in prompt_ids]
    
    outputs = llm.generate(texts, sampling_params=sampling_params)
    
    # Save raw output data
    raw_output_data = {
        'sample_id': i,
        'sample': sample,
        'prompt_text': outputs[0].prompt,
        'generation_text': outputs[0].outputs[0].text,
        'prompt_token_ids': outputs[0].prompt_token_ids,
        'generation_token_ids': list(outputs[0].outputs[0].token_ids),  # Convert to list for JSON serialization
    }
    raw_outputs.append(raw_output_data)
    
    print(f"Generated output for sample {i+1}/{num_samples}")

# Save raw outputs
raw_outputs_file = "raw_outputs.json"
with open(raw_outputs_file, 'w') as f:
    json.dump(raw_outputs, f, indent=2)

print(f"Saved {len(raw_outputs)} raw outputs to {raw_outputs_file}")

# Step 2: Create structured objects
print("\nStep 2: Creating structured objects")
try:
    results = []
    for raw_output in raw_outputs:
        print(f"Processing sample {raw_output['sample_id']}...")
        
        # Mock output object for create_structured_object function
        class MockOutput:
            def __init__(self, raw_data):
                self.prompt = raw_data['prompt_text']
                self.prompt_token_ids = raw_data['prompt_token_ids']
                self.outputs = [MockCompletionOutput(raw_data)]
        
        class MockCompletionOutput:
            def __init__(self, raw_data):
                self.text = raw_data['generation_text']
                self.token_ids = raw_data['generation_token_ids']
        
        mock_output = MockOutput(raw_output)
        structured_obj = create_structured_object(raw_output['sample'], mock_output, raw_output['sample_id'])
        results.append(structured_obj)
        
        print(f"Successfully processed sample {raw_output['sample_id']}")

    # Save to JSONL file
    output_file = "structured_results.jsonl"
    with open(output_file, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')

    print(f"Saved {len(results)} results to {output_file}")

    # Print first result for verification
    print("\nFirst result preview:")
    print(f"ID: {results[0]['id']}")
    print(f"Question: {results[0]['question'][:100]}...")
    print(f"Answer: {results[0]['answer_text']}")
    print(f"Confidence: {results[0]['confidence']}")
    print(f"Correct: {results[0]['correct']}")
    print(f"Brier: {results[0]['brier']:.4f}")
    print(f"Reasoning spans: {len(results[0]['reasoning_sentence_spans'])}")
    print(f"Analysis spans: {len(results[0]['analysis_sentence_spans'])}")

except Exception as e:
    print(f"Error in object creation: {e}")
    print("Raw outputs have been saved. You can debug the create_structured_object function separately if needed.")
