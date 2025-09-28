# Confidence Interpretability

A research project analyzing how error injection affects model confidence calibration in mathematical reasoning tasks.

## Overview

This project investigates the relationship between reasoning errors and confidence scores in language models. We inject different types and quantities of errors into mathematical reasoning traces and analyze how model confidence changes.

## Key Features

- **Error Injection**: Automated injection of logical, spelling, and grammar errors into reasoning traces
- **Confidence Analysis**: Comprehensive analysis of confidence score changes across different error types
- **Attention Analysis**: Investigation of attention patterns between reasoning and confidence tokens
- **Batch Processing**: Efficient pipeline for processing large datasets

## Main Components

### Core Scripts
- `src/inject_errors*.py` - Error injection utilities (logical errors)
- `src/inject_spelling_grammar_errors*.py` - Spelling/grammar error injection
- `src/generate*.py` - Model generation and completion utilities
- `src/analyze_*.py` - Various confidence and error analysis scripts

### Analysis Tools
- `src/attention_analysis.py` - Attention pattern analysis
- `src/category_attention_analysis.py` - Category-based attention analysis
- `src/jaccard_analysis.py` - Similarity analysis between error types

### Visualization
- `src/plots.py` - Plotting utilities
- `src/create_*.py` - Specific visualization generators

## Setup

1. Set your OpenAI API key:
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Key Findings

- **Counter-intuitive result**: More errors don't always lead to larger confidence drops
- **Error type matters**: Spelling/grammar errors vs logical errors have different impacts
- **Context dependency**: Confidence changes vary significantly based on problem correctness

## Data

The `data/` directory contains processed datasets with error injections and analysis results. The `figures/` directory contains generated visualizations and plots.

## Research Context

This work builds on confidence calibration research and interpretability studies in language models, with a focus on mathematical reasoning tasks using the `mehuldamani/big-math-digits-v2-brier-base-tabc` model.
