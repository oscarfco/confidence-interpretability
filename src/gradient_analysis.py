#!/usr/bin/env python3
"""
Enhanced attention analysis for answer vs confidence token spans.
Extract attention patterns for entire spans and map to reasoning sentences.
"""

import json
import torch
import numpy as np
import gc
from pathlib import Path
from transformer_lens import HookedTransformer
from transformers import AutoTokenizer

def print_memory_usage():
    """Print current GPU memory usage"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        reserved = torch.cuda.memory_reserved() / 1024**3    # GB
        print(f"GPU Memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")
    else:
        print("CUDA not available")

def load_all_examples(data_file):
    """Load all examples from structured_results.jsonl"""
    examples = []
    with open(data_file, 'r') as f:
        for line in f:
            example = json.loads(line.strip())
            examples.append(example)
    return examples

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
        device_map='cpu'  # Keep on CPU to avoid double GPU usage
    )
    
    # Load with transformer_lens, using the base model architecture
    # This model is based on Qwen2.5-7B-Instruct
    print("Loading HookedTransformer...")
    model = HookedTransformer.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct",  # Base architecture
        hf_model=hf_model,  # Use the loaded custom model
        dtype=torch.float16,
        device='cuda'  # Move to CUDA
    )
    
    # Increase the model's max context length to handle longer sequences
    # Qwen2.5 uses RoPE so it can extrapolate to longer sequences
    original_n_ctx = model.cfg.n_ctx
    model.cfg.n_ctx = 2600  # Increase from 2048 to 2600 to handle longer examples
    print(f"Increased max context length from {original_n_ctx} to {model.cfg.n_ctx}")
    
    # Clean up the HF model to free memory
    del hf_model
    torch.cuda.empty_cache()
    gc.collect()
        
    return model, tokenizer

def find_token_positions(tokens, spans):
    """Find token positions corresponding to sentence spans"""
    sentence_tokens = {}
    for i, span in enumerate(spans):
        start_token, end_token = span['start'], span['end']
        sentence_tokens[i] = list(range(start_token, end_token))
    return sentence_tokens

def extract_span_tokens(spans):
    """Extract all token positions from spans"""
    if isinstance(spans, dict):
        # Single span
        return list(range(spans['start'], spans['end']))
    else:
        # Multiple spans
        all_tokens = []
        for span in spans:
            all_tokens.extend(list(range(span['start'], span['end'])))
        return all_tokens

def extract_span_attention_patterns(model, tokens, answer_spans, confidence_spans, analysis_spans, reasoning_spans):
    """Extract attention patterns for entire spans and average across tokens in each span"""
    # Convert to tensor
    input_ids = torch.tensor([tokens]).to(model.cfg.device)
    seq_len = input_ids.shape[1]
    print(f"Processing sequence of length: {seq_len}")
    
    # Check if sequence exceeds model's maximum context length
    max_ctx_len = getattr(model.cfg, 'n_ctx', 2048)  # Default to 2048 if not specified
    if seq_len > max_ctx_len:
        print(f"Warning: Sequence length {seq_len} exceeds model max context {max_ctx_len}")
        print("Truncating to fit model context window...")
        
        # Smart truncation: keep the end of the sequence (where answer/confidence/analysis typically are)
        # and as much reasoning as possible
        input_ids = input_ids[:, -max_ctx_len:]
        
        # Update token positions for all spans to account for truncation
        offset = seq_len - max_ctx_len
        
        # Adjust span positions (only keep spans that are still within the truncated sequence)
        def adjust_spans(spans, offset, max_len):
            adjusted = []
            for span in spans:
                new_start = span['start'] - offset
                new_end = span['end'] - offset
                # Only keep spans that are at least partially within the truncated sequence
                if new_end > 0 and new_start < max_len:
                    adjusted.append({
                        'start': max(0, new_start),
                        'end': min(max_len, new_end),
                        'sentence': span.get('sentence', '')
                    })
            return adjusted
        
        # Adjust all spans
        answer_spans = adjust_spans(answer_spans if isinstance(answer_spans, list) else [answer_spans], offset, max_ctx_len)
        confidence_spans = adjust_spans(confidence_spans if isinstance(confidence_spans, list) else [confidence_spans], offset, max_ctx_len)
        analysis_spans = adjust_spans(analysis_spans if isinstance(analysis_spans, list) else [analysis_spans], offset, max_ctx_len)
        reasoning_spans = adjust_spans(reasoning_spans, offset, max_ctx_len)
        
        seq_len = max_ctx_len
        print(f"Truncated to length: {seq_len}")
    
    # Only cache the attention patterns from the final layer to save memory
    last_layer_idx = model.cfg.n_layers - 1
    cache_filter = lambda name: name == f"blocks.{last_layer_idx}.attn.hook_pattern"
    
    # Run model with minimal cache - only final layer attention patterns
    with torch.no_grad():  # Don't need gradients, saves memory
        logits, cache = model.run_with_cache(
            input_ids, 
            names_filter=cache_filter,
            device="cpu"  # Store cache on CPU to save GPU memory
        )
    
    # Extract attention patterns (shape: [batch, head, seq_len, seq_len])
    attention_patterns = cache[f"blocks.{last_layer_idx}.attn.hook_pattern"]
    attention_patterns = attention_patterns.squeeze(0)  # Remove batch dimension
    attention_patterns = attention_patterns.to("cpu")  # Move to CPU
    
    # Average over heads for simplicity
    avg_attention = attention_patterns.mean(dim=0)  # [seq_len, seq_len]
    avg_attention = avg_attention.numpy()
    
    # Clear cache and intermediate tensors to free memory
    del cache, logits, attention_patterns, input_ids
    torch.cuda.empty_cache()  # Force GPU memory cleanup
    gc.collect()  # Python garbage collection
    
    # Extract token ranges for each span type
    answer_tokens = extract_span_tokens(answer_spans)
    confidence_tokens = extract_span_tokens(confidence_spans)
    analysis_tokens = extract_span_tokens(analysis_spans)
    reasoning_tokens = []
    for span in reasoning_spans:
        reasoning_tokens.extend(list(range(span['start'], span['end'])))
    
    # Average attention across tokens in each span
    def average_span_attention(token_positions):
        if not token_positions:
            return None
        valid_positions = [pos for pos in token_positions if pos < avg_attention.shape[0]]
        if not valid_positions:
            return None
        # Average attention from all tokens in the span
        span_attention = avg_attention[valid_positions, :].mean(axis=0)
        return span_attention
    
    answer_attention = average_span_attention(answer_tokens)
    confidence_attention = average_span_attention(confidence_tokens)
    analysis_attention = average_span_attention(analysis_tokens)
    
    return answer_attention, confidence_attention, analysis_attention

def aggregate_span_to_sentences(attention_weights, sentence_tokens):
    """Aggregate span-level attention to sentence level"""
    if attention_weights is None:
        return {}
    
    sentence_scores = {}
    
    for sent_idx, token_positions in sentence_tokens.items():
        # Sum attention over tokens in this sentence
        sentence_score = sum(attention_weights[pos] for pos in token_positions 
                           if pos < len(attention_weights))
        sentence_scores[sent_idx] = sentence_score
    
    # Normalize to sum to 1
    total = sum(sentence_scores.values())
    if total > 0:
        sentence_scores = {k: v/total for k, v in sentence_scores.items()}
    
    return sentence_scores

def analyze_example(example, model, tokenizer):
    """Analyze one example for attention patterns"""
    print(f"\nAnalyzing example: {example['id']}")
    
    # Get tokens and spans
    tokens = example['tokens']
    reasoning_spans = example['reasoning_sentence_spans']
    answer_spans = example['answer_sentence_spans']
    confidence_spans = example['confidence_sentence_spans']
    analysis_spans = example['analysis_sentence_spans']
    
    # Find sentence token positions
    reasoning_tokens = find_token_positions(tokens, reasoning_spans)
    
    # Get span information
    answer_token_range = extract_span_tokens(answer_spans)
    confidence_token_range = extract_span_tokens(confidence_spans)
    analysis_token_range = extract_span_tokens(analysis_spans)
    reasoning_token_range = []
    for span in reasoning_spans:
        reasoning_token_range.extend(list(range(span['start'], span['end'])))
    
    print(f"Answer span: {len(answer_token_range)} tokens")
    print(f"Confidence span: {len(confidence_token_range)} tokens") 
    print(f"Analysis span: {len(analysis_token_range)} tokens")
    print(f"Reasoning span: {len(reasoning_token_range)} tokens")
    print(f"Reasoning sentences: {len(reasoning_spans)}")
    
    # Extract attention patterns for entire spans
    answer_attention, confidence_attention, analysis_attention = extract_span_attention_patterns(
        model, tokens, answer_spans, confidence_spans, analysis_spans, reasoning_spans
    )
    
    # Aggregate to sentences
    answer_sentence_importance = aggregate_span_to_sentences(answer_attention, reasoning_tokens)
    confidence_sentence_importance = aggregate_span_to_sentences(confidence_attention, reasoning_tokens)
    analysis_sentence_importance = aggregate_span_to_sentences(analysis_attention, reasoning_tokens)
    
    return {
        'id': example['id'],
        'reasoning_sentences': [span['sentence'] for span in reasoning_spans],
        'answer_sentence_importance': answer_sentence_importance,
        'confidence_sentence_importance': confidence_sentence_importance,
        'analysis_sentence_importance': analysis_sentence_importance,
        'answer_attention': answer_attention,
        'confidence_attention': confidence_attention,
        'analysis_attention': analysis_attention,
        'span_info': {
            'answer_tokens': len(answer_token_range),
            'confidence_tokens': len(confidence_token_range),
            'analysis_tokens': len(analysis_token_range),
            'reasoning_tokens': len(reasoning_token_range)
        }
    }

def print_results(results):
    """Print analysis results in a readable format"""
    print(f"\n{'='*50}")
    print(f"ENHANCED ATTENTION ANALYSIS RESULTS")
    print(f"{'='*50}")
    
    print(f"\nExample ID: {results['id']}")
    
    print(f"\nSpan Information:")
    print(f"  Answer span: {results['span_info']['answer_tokens']} tokens")
    print(f"  Confidence span: {results['span_info']['confidence_tokens']} tokens")
    print(f"  Analysis span: {results['span_info']['analysis_tokens']} tokens")
    print(f"  Reasoning span: {results['span_info']['reasoning_tokens']} tokens")
    
    print(f"\nReasoning sentences:")
    for i, sentence in enumerate(results['reasoning_sentences']):
        print(f"  {i}: {sentence}")
    
    print(f"\nAnswer Span Attention to Reasoning Sentences:")
    if results['answer_sentence_importance']:
        for sent_idx, score in sorted(results['answer_sentence_importance'].items(), 
                                    key=lambda x: x[1], reverse=True):
            print(f"    Sentence {sent_idx}: {score:.3f}")
    else:
        print("    No answer attention data")
    
    print(f"\nConfidence Span Attention to Reasoning Sentences:")
    if results['confidence_sentence_importance']:
        for sent_idx, score in sorted(results['confidence_sentence_importance'].items(), 
                                    key=lambda x: x[1], reverse=True):
            print(f"    Sentence {sent_idx}: {score:.3f}")
    else:
        print("    No confidence attention data")
    
    print(f"\nAnalysis Span Attention to Reasoning Sentences:")
    if results['analysis_sentence_importance']:
        for sent_idx, score in sorted(results['analysis_sentence_importance'].items(), 
                                    key=lambda x: x[1], reverse=True):
            print(f"    Sentence {sent_idx}: {score:.3f}")
    else:
        print("    No analysis attention data")

def main():
    """Main analysis function"""
    # Paths
    data_file = Path(__file__).parent.parent / "data" / "structured_results.jsonl"
    model_name = "mehuldamani/big-math-digits-v2-brier-base-tabc"
    
    # Load all examples
    print("Loading all examples...")
    examples = load_all_examples(data_file)
    print(f"Loaded {len(examples)} examples")
    
    # Load model
    print("Loading model...")
    model, tokenizer = load_model_and_tokenizer(model_name)
    
    # Analyze all examples
    print("Running enhanced attention analysis on all samples...")
    print_memory_usage()
    all_results = []
    
    for i, example in enumerate(examples):
        print(f"Processing example {i+1}/{len(examples)}: {example['id']}")
        
        # Print memory before processing
        if i % 10 == 0:  # Every 10 examples
            print_memory_usage()
        
        try:
            results = analyze_example(example, model, tokenizer)
            
            # Remove long attention arrays as requested
            clean_results = {
                'id': results['id'],
                'reasoning_sentences': results['reasoning_sentences'],
                'answer_sentence_importance': results['answer_sentence_importance'],
                'confidence_sentence_importance': results['confidence_sentence_importance'],
                'analysis_sentence_importance': results['analysis_sentence_importance'],
                'span_info': results['span_info']
            }
            
            all_results.append(clean_results)
            
            # Aggressive memory cleanup after each sample
            del results, clean_results
            torch.cuda.empty_cache()
            gc.collect()
            
        except Exception as e:
            print(f"Error processing example {example['id']}: {e}")
            # Clear memory even on error
            torch.cuda.empty_cache()
            gc.collect()
            continue
    
    print(f"Successfully processed {len(all_results)} examples")
    
    # Save all results to data directory
    output_file = Path(__file__).parent.parent / "data" / "enhanced_attention_analysis_all_samples.json"
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\nAll results saved to: {output_file}")
    print(f"Total samples processed: {len(all_results)}")

if __name__ == "__main__":
    main()