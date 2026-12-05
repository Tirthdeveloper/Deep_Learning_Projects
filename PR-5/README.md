# Deep Learning PR 5 — Sentiment Analysis with SimpleRNN, LSTM, and GRU

Binary sentiment classification (**positive** vs **negative**) on the **IMDB Dataset of 50K Movie Reviews** using TensorFlow 2 / Keras (`SimpleRNN`, `LSTM`, `Stacked LSTM`, and `GRU`), contrasted against an order-blind feed-forward ANN baseline. All recurrent embeddings are trained from scratch (unidirectional, no pretrained vectors or attention).

---

## Dataset & Citation

- **Kaggle Dataset:** [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) (`IMDB Dataset.csv`, 50,000 raw English reviews — 25,000 positive, 25,000 negative).
- **Original Source Citation:**
  > Andrew L. Maas, Raymond E. Daly, Peter T. Pham, Dan Huang, Andrew Y. Ng, and Christopher Potts. (2011). *Learning Word Vectors for Sentiment Analysis*. The 49th Annual Meeting of the Association for Computational Linguistics (ACL 2011), Stanford AI Lab.

*(Note: `IMDB Dataset.csv` is excluded from Git via `.gitignore` due to file size; download it from the Kaggle link above into the project root before running `DL_PR5.ipynb`.)*

---

## Preprocessing Summary

1. **Deduplication before splitting:** Found and removed **418 exact duplicate reviews** (`50,000 → 49,582` rows) *before* splitting to prevent train/test data leakage.
2. **Text cleaning (`clean_text`):** Lowercased text, stripped HTML tags (`<.*?>`), removed characters other than letters and apostrophes (keeping contractions like `don't` and `can't`), and preserved stop-words (`not`, `no`, `never`) because word order and negation flip sentiment.
3. **Length analysis & padding:** Cleaned review lengths are right-skewed (`mean = 230.0`, `median = 172.0`, `90th percentile = 449.0`, `95th percentile = 587.0`, `max = 2,462` words). Selected **`MAXLEN = 450`** (90th percentile rounded) with `padding='pre'` and `truncating='pre'` so the final hidden state `h(T)` is built from real review words rather than trailing zeros.
4. **Leakage-free tokenisation:** Performed an 80/20 stratified `train_test_split(random_state=42)` (`39,665` train / `9,917` test) *before* fitting `Tokenizer(num_words=10000, oov_token='<OOV>')` on training texts only.

---

## Recurrent Architectures Studied

### SimpleRNN
A SimpleRNN processes a sequence step by step with shared weights ($h(t) = \tanh(W_{xh}x(t) + W_{hh}h(t-1) + b)$), requiring only `6,208` recurrent parameters (`326,273` total) regardless of sequence length. However, Backpropagation Through Time (BPTT) multiplies gradients by $W_{hh}^T \cdot \operatorname{diag}(1 - h(t)^2)$ at every step, causing gradients to vanish exponentially over long reviews (`1.19e-14` at step 1 vs `6.73e-03` at step 450) and limiting SimpleRNN to `0.8459` test accuracy (`0.8164` on reviews >250 words).

### LSTM (Long Short-Term Memory)
An LSTM introduces a protected **cell state** $C(t)$ ("conveyor belt") regulated by three gates — forget $f(t)$, input $i(t)$, and output $o(t)$ — plus a candidate state $g(t)$ (`24,832` recurrent parameters, `4×` SimpleRNN). Because $C(t) = f(t) \odot C(t-1) + i(t) \odot g(t)$ is additive, gradients travel backward along $C(t)$ without repeated dense-matrix and $\tanh$ shrinkage, sustaining early-step gradient flow (`3.41e-06` mean norm across `t=1..50`) and lifting test accuracy to **`0.8861`** (`ROC-AUC = 0.9504`).

### GRU (Gated Recurrent Unit)
A GRU streamlines the gated cell by merging the forget and input gates into a single **update gate** $z(t)$ alongside a **reset gate** $r(t)$ and eliminating the separate cell state (`18,816` recurrent parameters with `reset_after=True`, ~76% of LSTM). Its direct interpolation $h(t) = (1 - z(t))\odot h(t-1) + z(t)\odot\tilde{h}(t)$ achieved the strongest gradient preservation (`1.24e-04` mean norm across `t=1..50`) and the highest overall test performance: **`0.8970`** accuracy, **`0.8946`** F1, and **`0.9603`** ROC-AUC.

---

## Gradient-Norm Analysis Across Time Steps

![Gradient Norm per Time Step — SimpleRNN vs LSTM vs GRU](plots/gradient_norms_all_cells.png)

*Figure: Mean L2 norm of $\partial L / \partial h(t)$ across 450 time steps on a batch of 64 IMDB test reviews (log scale). SimpleRNN gradients collapse by more than 10 orders of magnitude before step 125 due to vanishing gradients, whereas GRU and LSTM sustain non-vanishing gradient flow all the way back to step 1.*

---

## Model Comparison Results

| Model | Parameters | Time per Epoch (s) | Epochs Trained | Test Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ANN Baseline | 1,241,729 | 3.53 | 5 | 0.8579 | 0.8581 | 0.8590 | 0.8585 | 0.9323 |
| SimpleRNN | 326,273 | 21.63 | 8 | 0.8459 | 0.8519 | 0.8389 | 0.8453 | 0.9135 |
| LSTM | 344,897 | 73.24 | 6 | 0.8861 | 0.9011 | 0.8682 | 0.8844 | 0.9504 |
| Stacked LSTM | 357,281 | 189.38 | 10 | 0.8818 | 0.8852 | **0.8784** | 0.8818 | 0.9503 |
| **GRU** | 338,881 | 126.50 | 6 | **0.8970** | **0.9200** | 0.8706 | **0.8946** | **0.9603** |

---

## Recommendation

For a production sentiment analysis service, **GRU (`units=64`)** is recommended: it delivers the top Test Accuracy (`0.8970`), F1 (`0.8946`), Precision (`0.9200`), and ROC-AUC (`0.9603`), stays robust on long >250-word reviews (`0.8874` vs SimpleRNN's `0.8164`), and uses 24% fewer recurrent parameters than LSTM (`18,816` vs `24,832`). **LSTM (`units=64`)** is a strong runner-up (`0.8861` accuracy) with faster fused CPU per-epoch runtime (`73.24s` vs `126.50s`). Key architectural limitations remain: embeddings trained from scratch lack pretrained semantic knowledge, and unidirectional reading struggles with double negation and subtle sarcasm.

---

## Repository Contents

- `DL_PR5.ipynb` — Complete executed Jupyter Notebook covering Tasks 1–7
- `DL_PR5.html` — Static HTML export of the executed notebook
- `plots/` — All saved visualizations and `results_table.csv`
- `requirements.txt` — Python dependencies

---

## Video

- **Recorded Explanation (Face + Screen):** `DL_PR5_YourName_GRID.mp4`
- **Video Link:** `[Paste your Google Drive / Unlisted YouTube link here]`

---

## Tools Used

- **Deep Learning:** TensorFlow 2.20.0 / Keras
- **Data & Metrics:** pandas 2.3.3, NumPy 2.3.4, scikit-learn 1.8.0
- **Visualisation:** Matplotlib 3.10.8, Seaborn 0.13.2
- **Environment:** Python 3.13.7, Jupyter Notebook & nbconvert 7.17.2
