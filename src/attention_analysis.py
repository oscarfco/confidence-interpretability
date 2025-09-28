#!/usr/bin/env python3
"""
Attention analysis for answer vs confidence tokens.
Extract attention patterns and map to reasoning sentences.
"""

import json
import torch
import numpy as np
from pathlib import Path
from transformer_lens import HookedTransformer
from transformers import AutoTokenizer

def load_one_example(data_file):
    """Load the first example from structured_results.jsonl"""
    with open(data_file, 'r') as f:
        example = json.loads(f.readline().strip())
    return example

def load_model_and_tokenizer(model_name):
    """Load the model using transformer_lens"""
    print(f"Loading model: {model_name}")
    
    # Load tokenizer separately for text processing
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # For custom models, we need to load the HF model first and specify the original model name
    from transformers import AutoModelForCausalLM
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map='auto' if torch.cuda.is_available() else 'cpu'
    )
    
    # Load with transformer_lens, using the base model architecture
    # This model is based on Qwen2.5-7B-Instruct
    model = HookedTransformer.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct",  # Base architecture
        hf_model=hf_model,  # Use the loaded custom model
        dtype=torch.float16,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    return model, tokenizer

def find_token_positions(tokens, spans):
    """Find token positions corresponding to sentence spans"""
    sentence_tokens = {}
    for i, span in enumerate(spans):
        start_token, end_token = span['start'], span['end']
        sentence_tokens[i] = list(range(start_token, end_token))
    return sentence_tokens

def extract_attention_patterns(model, tokens, answer_positions, confidence_positions):
    """Extract attention patterns at specific token positions"""
    # Convert to tensor
    input_ids = torch.tensor([tokens]).to(model.cfg.device)
    
    # Run model with cache to get attention patterns
    logits, cache = model.run_with_cache(input_ids)
    
    # Extract attention patterns (shape: [batch, head, seq_len, seq_len])
    attention_patterns = cache['pattern', model.cfg.n_layers - 1]  # Last layer
    attention_patterns = attention_patterns.squeeze(0)  # Remove batch dimension
    
    # Average over heads for simplicity
    avg_attention = attention_patterns.mean(dim=0)  # [seq_len, seq_len]
    
    # Extract attention at answer and confidence positions
    answer_attention = {}
    confidence_attention = {}
    
    for pos in answer_positions:
        if pos < avg_attention.shape[0]:
            answer_attention[pos] = avg_attention[pos, :].cpu().numpy()
    
    for pos in confidence_positions:
        if pos < avg_attention.shape[0]:
            confidence_attention[pos] = avg_attention[pos, :].cpu().numpy()
    
    return answer_attention, confidence_attention

def aggregate_to_sentences(attention_dict, sentence_tokens, seq_len):
    """Aggregate token-level attention to sentence level"""
    sentence_importance = {}
    
    for attn_pos, attn_weights in attention_dict.items():
        sentence_scores = {}
        
        for sent_idx, token_positions in sentence_tokens.items():
            # Sum attention over tokens in this sentence
            sentence_score = sum(attn_weights[pos] for pos in token_positions 
                               if pos < len(attn_weights))
            sentence_scores[sent_idx] = sentence_score
        
        # Normalize to sum to 1
        total = sum(sentence_scores.values())
        if total > 0:
            sentence_scores = {k: v/total for k, v in sentence_scores.items()}
        
        sentence_importance[attn_pos] = sentence_scores
    
    return sentence_importance

def analyze_example(example, model, tokenizer):
    """Analyze one example for attention patterns"""
    print(f"\nAnalyzing example: {example['id']}")
    
    # Get tokens and spans
    tokens = example['tokens']
    reasoning_spans = example['reasoning_sentence_spans']
    answer_spans = example['answer_sentence_spans']
    confidence_spans = example['confidence_sentence_spans']
    
    # Find sentence token positions
    reasoning_tokens = find_token_positions(tokens, reasoning_spans)
    
    # Find answer and confidence token positions
    answer_positions = [answer_spans['start']] if isinstance(answer_spans, dict) else [span['start'] for span in answer_spans]
    confidence_positions = [confidence_spans['start']] if isinstance(confidence_spans, dict) else [span['start'] for span in confidence_spans]
    
    print(f"Answer positions: {answer_positions}")
    print(f"Confidence positions: {confidence_positions}")
    print(f"Reasoning sentences: {len(reasoning_spans)}")
    
    # Extract attention patterns
    answer_attention, confidence_attention = extract_attention_patterns(
        model, tokens, answer_positions, confidence_positions
    )
    
    # Aggregate to sentences
    answer_sentence_importance = aggregate_to_sentences(
        answer_attention, reasoning_tokens, len(tokens)
    )
    confidence_sentence_importance = aggregate_to_sentences(
        confidence_attention, reasoning_tokens, len(tokens)
    )
    
    return {
        'id': example['id'],
        'reasoning_sentences': [span['sentence'] for span in reasoning_spans],
        'answer_sentence_importance': answer_sentence_importance,
        'confidence_sentence_importance': confidence_sentence_importance,
        'answer_attention': answer_attention,
        'confidence_attention': confidence_attention
    }

def print_results(results):
    """Print analysis results in a readable format"""
    print(f"\n{'='*50}")
    print(f"ATTENTION ANALYSIS RESULTS")
    print(f"{'='*50}")
    
    print(f"\nExample ID: {results['id']}")
    print(f"\nReasoning sentences:")
    for i, sentence in enumerate(results['reasoning_sentences']):
        print(f"  {i}: {sentence}")
    
    print(f"\nAnswer Token Attention to Reasoning Sentences:")
    for pos, scores in results['answer_sentence_importance'].items():
        print(f"  Answer position {pos}:")
        for sent_idx, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
            print(f"    Sentence {sent_idx}: {score:.3f}")
    
    print(f"\nConfidence Token Attention to Reasoning Sentences:")
    for pos, scores in results['confidence_sentence_importance'].items():
        print(f"  Confidence position {pos}:")
        for sent_idx, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
            print(f"    Sentence {sent_idx}: {score:.3f}")

def main():
    """Main analysis function"""
    # Paths
    data_file = Path(__file__).parent.parent / "data" / "structured_results.jsonl"
    model_name = "mehuldamani/big-math-digits-v2-brier-base-tabc"
    
    # Load one example
    print("Loading example...")
    example = load_one_example(data_file)
    
    # Load model
    print("Loading model...")
    model, tokenizer = load_model_and_tokenizer(model_name)
    
    # Analyze
    print("Running attention analysis...")
    results = analyze_example(example, model, tokenizer)
    
    # Print results
    print_results(results)
    
    # Save results
    output_file = Path(__file__).parent.parent / "figures" / "attention_analysis_example.json"
    with open(output_file, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = results.copy()
        for key in ['answer_attention', 'confidence_attention']:
            serializable_results[key] = {
                str(k): v.tolist() if hasattr(v, 'tolist') else v 
                for k, v in results[key].items()
            }
        json.dump(serializable_results, f, indent=2)
    
    print(f"\nResults saved to: {output_file}")

if __name__ == "__main__":
    main()