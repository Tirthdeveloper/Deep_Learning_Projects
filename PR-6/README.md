# Deep Learning — Practical Report 6 (PR 6)
## Opening the Transformer: Attention, Encoder, Decoder and Inference with Pretrained Models

An end-to-end exploration and verification of the Transformer architecture using pretrained Hugging Face models on CPU—without any model training or fine-tuning. All six tasks in [`DL_PR6.ipynb`](DL_PR6.ipynb) (also exported as [`DL_PR6.html`](DL_PR6.html)) implement core Transformer equations from scratch in NumPy, verify them numerically against real PyTorch weights, evaluate zero-shot sentiment classification on 200 IMDB reviews, measure practical Transformer limitations, and combine all three model families into a reusable `text_toolkit()` application.

---

## Pretrained Models Used

| Hugging Face Model ID | Transformer Family | Architecture | Used For |
| :--- | :--- | :--- | :--- |
| `distilbert-base-uncased-finetuned-sst-2-english` | Encoder-only | 6 layers, 12 heads, hidden size 768 (~67.0M params) | Sentiment pipeline, tokenizer & anatomy study, Layer-0 Head-0 attention verification, multi-head inspection, learned position & LayerNorm study, 200-review IMDB evaluation, sequence-length timing |
| `distilbert-base-uncased` | Encoder-only | 6 layers, 12 heads, hidden size 768 | Bidirectional `[MASK]` fill-mask inference (Task 4.4) |
| `gpt2` | Decoder-only | 12 layers, 12 heads, hidden size 768 (~124M params) | Causal mask verification (`np.triu < 1e-6`), manual greedy decoding loop, 5 decoding strategies, KV-cache speed-up timing, factual hallucination check |
| `t5-small` | Encoder-Decoder | 6 + 6 layers, 8 heads, hidden size 512 (~60M params) | English-to-French translation, paragraph summarization, cross-attention alignment heatmap, `text_toolkit()` |

> **Dataset:** A 200-review sample of the public IMDB test split (`load_dataset("stanfordnlp/imdb", split="test").shuffle(seed=42).select(range(200))` with fallback from `"imdb"`).

---

## Core Transformer Concepts

### 1. Self-Attention
Self-attention transforms each token vector into three learned projections: a **Query ($Q$)** representing what information the token seeks, a **Key ($K$)** advertising what the token offers, and a **Value ($V$)** carrying the content passed forward. Pairwise compatibility scores $Q K^T / \sqrt{d_k}$ are normalized with softmax so every token forms a context-aware weighted average of all Value vectors in parallel. Dividing by $\sqrt{d_k}$ keeps dot-product variance near $1.0$, preventing softmax saturation and vanishing gradients at large dimensions ($d_k = 256$). Recomputing DistilBERT Layer 0 Head 0 in NumPy matched the model's eager attention weights with a maximum absolute difference of **$2.52 \times 10^{-8}$** (well below `1e-4`).

### 2. Multi-Head Attention
A single attention matrix can capture only one relational pattern at a time. Multi-head attention splits $d_{\text{model}} = 768$ into $h = 12$ smaller subspaces of $d_k = 64$, giving each head independent $Q, K, V$ projections before concatenating and mixing them via `out_lin` at roughly the same compute cost as one full-width head. Inspecting DistilBERT's heads across Layers 0, 2, and 5 revealed clear specialization—including diagonal self-token tracking (Layer 0 Head 3), `[CLS]` / `[SEP]` / punctuation anchoring (Layer 0 Head 7, Layer 2 Head 4, Layer 5 Heads 1 & 10), and broad content linking (Layer 0 Head 0).

### 3. Positional Encoding
Because self-attention is permutation-equivariant (shuffling input rows simply shuffles output rows identically with max diff $2.22 \times 10^{-16}$), Transformers must inject token order explicitly. Fixed sinusoidal encodings pair geometric sine and cosine frequencies across dimensions so each position gets a unique signature and relative offsets correspond to linear rotations—dropping the cosine similarity of identical word embeddings at positions 3 and 20 from `1.0000` to `0.8261`. By contrast, DistilBERT learns an absolute `512 x 768` position table (imposing its 512-token context limit), while T5 uses relative position biases.

### 4. Layer Normalization
LayerNorm normalizes across the **feature dimension** of each token independently, avoiding BatchNorm's dependence on batch size and preventing `[PAD]` tokens in variable-length batches from corrupting real token statistics. Our NumPy implementation matched `torch.nn.LayerNorm(8)` within `torch.allclose(..., atol=1e-5)` with per-token means of `~0` and standard deviations of `~1`, whereas `BatchNorm1d` left per-token statistics unnormalized. DistilBERT's `embeddings.LayerNorm` learns 768-element $\gamma$ (`weight`) and $\beta$ (`bias`) vectors to preserve representational capacity after normalization.

### 5. Masked (Causal) Attention
Bidirectional encoders like DistilBERT attend both above and below the main diagonal (max upper-triangle weight `0.3399` in Layer 5), which is ideal for classification and `[MASK]` prediction but would leak future tokens during next-word generation. Causal self-attention adds $-\infty$ above the diagonal **before** softmax so future weights become $e^{-\infty} = 0$ and past weights automatically renormalize to sum to $1$. Inspecting GPT-2 Layer 11 Head 0 confirmed a strictly lower-triangular matrix with maximum upper-triangular entry `0.00e+00 < 1e-6`, whereas DistilBERT's padding mask yielded `0.00e+00` attention into `[PAD]` columns.

### 6. Cross-Attention
In encoder-decoder architectures such as `t5-small`, cross-attention bridges the source and target sequences: **Queries** come from the **decoder** hidden states while **Keys** and **Values** come from the final **encoder** output. This generalizes Luong dot attention into multi-head projected form, enabling each generated French token to attend selectively to the corresponding English source words (for instance `_maison` aligning with `_house` at `0.26` and `_petite` aligning with `_small` at `0.27`).

### 7. Autoregressive Inference & KV-Cache
Decoder models generate text one token at a time, taking `logits[:, -1, :]`, selecting or sampling the next token, appending it, and feeding the extended sequence back in—verified when our 20-step manual greedy loop matched `gpt2.generate(do_sample=False)` identically. Comparing five decoding strategies showed how greedy and beam search favor deterministic fluency while temperature (`0.7` vs `1.5`) and `top_k=50, top_p=0.9` trade off coherence against diversity. Enabling `use_cache=True` reuses past Key and Value vectors instead of recomputing earlier tokens at every step, reducing 100-token GPT-2 CPU generation time from **4.085 s** to **2.366 s** (**1.73x speed-up**).

---

## Key Visualizations

| Plot | Caption |
| :---: | :--- |
| ![Scaled Dot-Product Attention](plots/attention_scratch.png) | **Figure 1 (`plots/attention_scratch.png`):** NumPy 4x4 scaled dot-product attention heatmap confirming non-negative weights with every row summing to `1.0`. |
| ![Multi-Head Attention Patterns](plots/attention_heads.png) | **Figure 2 (`plots/attention_heads.png`):** Six DistilBERT heads across Layers 0, 2, and 5 showing self-token tracking, delimiter anchoring (`[CLS]`, `[SEP]`, `.`), and content linking. |
| ![Sinusoidal Positional Encoding](plots/positional_encoding.png) | **Figure 3 (`plots/positional_encoding.png`):** Sinusoidal positional encoding matrix across 50 positions and 128 dimensions, illustrating fast- and slow-varying frequency bands. |
| ![Causal Mask](plots/causal_mask.png) | **Figure 4 (`plots/causal_mask.png`):** Lower-triangular causal attention matrix built in NumPy by adding `-inf` above the diagonal prior to softmax. |
| ![T5 Cross-Attention](plots/cross_attention.png) | **Figure 5 (`plots/cross_attention.png`):** Last-layer mean cross-attention (8 heads) of `t5-small` translating `"The house is small."` to `"La maison est petite."`, showing `_maison -> _house` and `_petite -> _small`. |

---

## Evaluation Results (200 IMDB Reviews, Zero-Shot)

Evaluated `distilbert-base-uncased-finetuned-sst-2-english` on 200 shuffled IMDB test reviews (`seed=42`) **without any training or fine-tuning**:

| Metric (`max_length=512`) | Value |
| :--- | :--- |
| **Accuracy** | **0.8700** (174 / 200) |
| **Precision** | **0.8889** |
| **Recall** | **0.8333** |
| **F1-score** | **0.8602** |
| **Confusion Matrix** (`[Neg, Pos]`) | `[[94, 10], [16, 80]]` |

### Truncation Length Study

| `max_length` | Accuracy | F1-score | Runtime (s) |
| :---: | :---: | :---: | :---: |
| `64` | `0.7500` | `0.7253` | `2.86 s` |
| `128` | `0.7750` | `0.7692` | `5.61 s` |
| `256` | `0.8400` | `0.8261` | `11.96 s` |
| `512` | `0.8700` | `0.8602` | `24.97 s` |

![Truncation Accuracy](plots/truncation_accuracy.png)

---

## Measured Disadvantages in Practice

1. **Fixed Context Window & Growing Sequence-Length Cost:**
   - Cutting `max_length` from `512` to `64` tokens cost **12.0 percentage points** of accuracy (`0.8700 -> 0.7500`), and **18 / 200 reviews (9.0%)** exceeded `512` tokens (up to `1,453` tokens), losing tail text even at the maximum window.
   - Single forward-pass CPU latency grew from **12.43 ms** (`32` tokens) to **127.22 ms** (`512` tokens). At these small lengths on CPU, the curve appears near-linear because the $O(n \cdot d^2)$ FFN projections ($d=768$) dominate before the $O(n^2 \cdot d)$ attention term overtakes at multi-thousand-token contexts.
   ![Time vs Length](plots/time_vs_length.png)

2. **Factual Hallucination in Generative Models (`gpt2`):**
   - Under greedy decoding (30 new tokens) on three factual prompts, GPT-2 scored **0 / 3 Correct**:
     - `"The capital of Australia is ..."` $\rightarrow$ claimed *"the world's largest producer of coal..."* (**Wrong** — missed *Canberra*)
     - `"The author of the novel Pride and Prejudice is ..."` $\rightarrow$ claimed *"a former member of the National Security Council..."* (**Wrong** — missed *Jane Austen* and looped)
     - `"The inventor of the telephone was ..."` $\rightarrow$ claimed *"a man named John D. Rockefeller..."* (**Wrong** — missed *Alexander Graham Bell*)

---

## Repository Structure

```text
.
├── DL_PR6.ipynb          # Complete executed notebook (Tasks 1–6)
├── DL_PR6.html           # Exported static HTML report
├── requirements.txt      # Pinned Python library versions used
├── README.md             # Project documentation, concepts, results, and video link
└── plots/                # Saved figures from Tasks 2–6
    ├── attention_scratch.png
    ├── attention_heads.png
    ├── head_entropy.png
    ├── positional_encoding.png
    ├── learned_position_similarity.png
    ├── parameter_distribution.png
    ├── bidirectional_attention.png
    ├── causal_mask.png
    ├── bidirectional_vs_causal.png
    ├── cross_attention.png
    ├── confusion_matrix.png
    ├── truncation_accuracy.png
    └── time_vs_length.png
```

---

## Video

- **Video Walkthrough (5–10 min, Face PiP + Screen):** `[Paste your Google Drive or YouTube Unlisted link here after uploading DL_PR6_YourName_GRID.mp4]`
