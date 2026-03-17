# Multilingual NLI with GPT-2

Implementing GPT-2 from scratch and evaluating its multilingual Natural Language Inference (NLI) capabilities using the XNLI benchmark across 15 languages.

> 50.040 Natural Language Processing · Singapore University of Technology and Design

---

## Overview

Natural Language Inference (NLI) determines the logical relationship between a premise and hypothesis — classifying it as **entailment**, **contradiction**, or **neutral**. This project investigates whether GPT-2, an English-centric model, can generalise to multilingual NLI, and explores techniques to improve and compress its performance.

---

## Project Structure

```
├── task1_task2_extendedtask2.ipynb    # GPT-2 implementation, English NLI fine-tuning, model compression
├── task3.ipynb                        # Multilingual zero-shot transfer and fine-tuning
├── extendedtask1.ipynb                # Optimiser comparisons
├── extendedtask3_4.ipynb              # Mixed EN-ZH benchmarks + attention heatmaps
├── config.py                          # GPT-2 model configuration
├── utils.py                           # Shared utilities (caching, tokenisation helpers)
└── pretrain.txt                       # Toy pretraining corpus (English web text)
```

### Datasets (not included)

The following datasets must be downloaded separately and placed in the repo root:

| Dataset | Description | Download |
|---|---|---|
| XNLI 1.0 | 15-language NLI test/dev sets | [HuggingFace](https://huggingface.co/datasets/xnli) |
| XNLI-MT 1.0 | Machine-translated XNLI training data | [Facebook Research](https://github.com/facebookresearch/XNLI) |

```
# Expected directory structure after downloading
├── XNLI-1.0/
└── XNLI-MT-1.0/
```

---

## Tasks

### Task 1 — GPT-2 Implementation
Built a GPT-2 model from scratch with BPE tokenisation, causal self-attention, feed-forward layers, residual connections, and layer normalisation. Verified with toy pretraining on a small English corpus.

### Task 2 — English NLI Fine-tuning
Fine-tuned GPT-2 on the XNLI English dataset by framing classification as next-token prediction on label tokens. Best configuration achieved **82.04% test accuracy** (lr=5e-5, batch=16, 2 epochs, weight decay=0.01).

### Task 3 — Multilingual NLI
- **Zero-shot transfer**: Evaluated the English-fine-tuned model across all 15 XNLI languages. Spanish (47.56%) and French (43.19%) performed best among non-English languages.
- **Fertility analysis**: Used tokeniser fertility (tokens/words ratio) to identify well-supported languages. Latin-script languages (Spanish: 1.828, French: 1.755) showed strong tokeniser coverage.
- **Per-language fine-tuning**: Spanish improved to 67.90% (+20.34pp), French to 64.61% (+21.42pp).
- **Multilingual fine-tuning**: Training jointly on English, Spanish, and French — French benefited most (67.33%), while English saw a slight trade-off (79.86%).

### Extended Task 1 — Optimiser Comparison
Benchmarked AdamW, Cautious AdamW, Lion, Cautious Lion, and RMSProp on the 124M GPT-2 model.

| Optimiser | Test Accuracy (%) |
|---|---|
| AdamW | 82.04 |
| Cautious AdamW | **82.18** |
| Lion | 80.66 |
| Cautious Lion | 81.58 |
| RMSProp | 81.58 |

Cautious AdamW achieved the highest accuracy, though gains were marginal — advanced optimisers like Lion showed no benefit at this model scale.

### Extended Task 2 — Model Compression
Applied three compression techniques to the fine-tuned GPT-2:

| Method | Accuracy (%) |
|---|---|
| Baseline | 82.04 |
| Quantisation (FP32 → int8) | 81.73 |
| Pruning (20% weights) + fine-tuning | 66.91 |
| Knowledge Distillation (student model) | 54.66 |

### Extended Task 3 — Mixed EN-ZH NLI
Benchmarked three models on a code-switched English–Chinese NLI task (self-generated, 60 test examples):

| Model | Accuracy (%) |
|---|---|
| Qwen1.5-0.5B | **88.33** |
| Bloom-560m | 60.00 |
| GPT-2 (fine-tuned on Chinese NLI) | 41.67 |

Qwen's modern architecture (RoPE, RMSNorm, SwiGLU) and bilingual pretraining gave it a strong edge for code-switched inputs.

### Extended Task 4 — Attention Heatmaps
Visualised hypothesis-to-premise attention across all three NLI labels. Layer 1 showed the most interpretable patterns — focused attention on semantically related tokens for entailment, contradictory tokens for contradiction, and diffuse attention for neutral pairs.

---

## Results Summary

| Setting | Accuracy (%) |
|---|---|
| English NLI (Task 2) | 82.04 |
| Spanish zero-shot | 47.56 |
| Spanish per-language fine-tuned | 67.90 |
| French per-language fine-tuned | 64.61 |
| French multilingual fine-tuned | 67.33 |
| Quantised model | 81.73 |
| Mixed EN-ZH — Qwen1.5-0.5B | 88.33 |

---

## Setup

```bash
git clone https://github.com/Nicole-Cheah/multilingual-nli-gpt2.git
cd multilingual-nli-gpt2
pip install torch transformers numpy matplotlib
```

Download the XNLI datasets (see [Datasets](#datasets-not-included--too-large-for-github) above) and place them in the repo root before running the notebooks.

