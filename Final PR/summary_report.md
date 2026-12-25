# Summary Report — Deep Learning Practical Exam (Set C)

## Five Tasks and Datasets Used
This project implements five standalone Deep Learning and Computer Vision mini-projects inside `DeepLearning_Practical_Exam_SetC.ipynb`:

1. **ANN Multi-Class Classification:** Trained a Keras Sequential ANN (`13 → 16 → 8 → 3`) on the **Wine Recognition dataset** (178 samples, 13 features, 3 classes) using `StandardScaler` fit on the 80% training split.
2. **OpenCV Image Processing & Face Detection:** Processed **5 images** (`astronaut`, `coffee`, `chelsea`, `rocket`, `colorwheel`) using BGR-to-HSV conversion, blue-colour masking (`cv2.inRange`), morphological opening (`erode` + `dilate`), Sobel edge detection, and Haar-cascade face detection.
3. **CNN vs. ANN Digit Recognition:** Compared a 2-layer CNN (`Conv2D(16)` + `MaxPooling2D` + `Conv2D(32)` + `MaxPooling2D` + `Dense(64)`) against a flattened ANN baseline (`128 → 64 → 10`) on **MNIST** (20,000 train / 4,000 test images) and visualised the `Conv2D` feature maps.
4. **RNN (GRU) Time-Series Forecasting:** Built a `GRU(32) → Dense(1)` forecaster on **Daily Minimum Temperatures in Melbourne** (3,650 days, 1981–1990) with chronological 80/20 splitting, `MinMaxScaler` fit on training data only, and 30-day windows against a naive baseline.
5. **Pre-trained Hugging Face Transformers:** Evaluated zero-shot inference using `distilbert-base-uncased` (5 fill-mask sentences), `distilbert-base-cased-distilled-squad` (10 QA pairs across 5 India-related paragraphs, including 1 unanswerable and 1 Hinglish query), and `distilgpt2` (text generation comparing `temperature=0.5` vs `1.5`).

## New Concept Learned
Working closely with **gated recurrence in GRUs** and **encoder vs. decoder Transformer behaviour** highlighted how sequence models handle context differently. In Step 4, observing how a GRU's update and reset gates capture multi-day temperature momentum without data leakage clarified why chronological splits and training-only scaling are essential. In Step 5, seeing an extractive SQuAD encoder answer a Hinglish query (`0.4107` confidence) yet fail on an unanswerable question (`0.0515` confidence) demonstrated the practical limits of SQuAD v1.1 span prediction versus causal next-token generation.

## Results Achieved
- **Step 1 (ANN — Wine):** **100.00%** test accuracy across 36 test wines (saved as `ann_wine_model.h5`).
- **Step 2 (OpenCV):** Saved 33 processed images and grids in `outputs/`; detected **1 face** in `astronaut` at `minNeighbors=5`, while `minNeighbors=2` introduced a background false positive.
- **Step 3 (CNN — MNIST):** **97.22%** test accuracy with **56,714** parameters, outperforming the ANN baseline (**95.25%** accuracy with **109,386** parameters) with roughly half the parameter count (saved as `cnn_mnist_model.h5`).
- **Step 4 (RNN — Melbourne Temps):** GRU achieved **2.3139 °C RMSE** (**1.8273 °C MAE**), outperforming the naive baseline (**2.4859 °C RMSE**, **1.9513 °C MAE**) (saved as `rnn_temperature_model.h5`).
- **Step 5 (Transformers):** **9/10 (90%)** extractive QA accuracy, accurately rejecting only the unanswerable question as wrong.

## Next Steps With More Time & Compute
With additional time and GPU compute, I would train a lightweight transfer-learning vision detector (e.g., MobileNet-SSD or YOLOv8) to replace Haar cascades for rotated faces, expand the temperature forecaster with multivariate weather features and an Attention/Transformer baseline, and connect `distilgpt2` or an instruction-tuned LLM to a Retrieval-Augmented Generation (RAG) pipeline so generated answers remain grounded in verified Indian knowledge sources.
