# Deep Learning Practical Exam — Set C (`deep-learning-practical-exam-set-c`)

A self-contained collection of five practical Deep Learning and Computer Vision mini-projects built in a single reproducible Jupyter Notebook (`DeepLearning_Practical_Exam_SetC.ipynb`).

## Steps Covered

1. **Step 1 — ANN (Tabular Multi-Class Classification):** Keras Sequential ANN (`13 → 16 → 8 → 3` with Softmax) trained on the Wine Recognition dataset using `StandardScaler` and `categorical_crossentropy`.
2. **Step 2 — OpenCV (Image Processing & Face Detection):** Resizing (`256×256`), BGR → HSV conversion, blue colour masking (`cv2.inRange`), morphological cleaning (`erode` + `dilate`), Sobel edge detection, and Haar-cascade face detection across 5 images.
3. **Step 3 — CNN (MNIST Digit Recognition):** `Conv2D` + `MaxPooling2D` CNN compared against a flattened ANN baseline on 20,000 train / 4,000 test MNIST images, including confusion matrix, misclassified digits, and 16 `Conv2D` feature map visualisations.
4. **Step 4 — RNN / GRU (Time-Series Forecasting):** `GRU(32) → Dense(1)` trained on 30-day windows of Melbourne daily minimum temperatures with chronological splitting and `MinMaxScaler`, compared against a naive baseline.
5. **Step 5 — Transformers (Hugging Face Pipelines):** Zero-shot inference on India-focused text using `distilbert-base-uncased` (fill-mask), `distilbert-base-cased-distilled-squad` (extractive QA, including unanswerable & Hinglish queries), and `distilgpt2` (text generation with `temperature=0.5` vs `1.5`).
6. **Step 6 — Comparison & Reflection:** Cross-project results summary table and engineering reflection.

## Datasets

- **Wine Recognition Dataset:** `sklearn.datasets.load_wine` ([UCI Wine Dataset](https://archive.ics.uci.edu/dataset/109/wine)) — 178 rows, 13 features, 3 classes
- **OpenCV Images:** `skimage.data` (`astronaut`, `coffee`, `chelsea`, `rocket`, `colorwheel`)
- **MNIST Handwritten Digits:** `tensorflow.keras.datasets.mnist` — 20,000 train / 4,000 test subset
- **Daily Minimum Temperatures in Melbourne:** [Direct CSV on GitHub](https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv) — 3,650 days (1981–1990)
- **Transformers Text:** 5 custom India-themed paragraphs (ISRO, Taj Mahal, Indian Railways, UPI, Mumbai), 10 QA pairs, 5 masked sentences, 3 prompts

## Results Summary

| Step / Topic | Task Type | Dataset Used | Key Metric | Result Achieved |
| :--- | :--- | :--- | :--- | :--- |
| Step 1 — ANN | Multi-class Classification | Wine Recognition (178 rows, 13 features) | Test Accuracy | **100.00%** |
| Step 2 — OpenCV | Preprocessing & Detection | 5 `skimage` images (256×256) | Faces Detected | **1 face** (`astronaut`) |
| Step 3 — CNN | Image Classification | MNIST (20k train / 4k test) | Test Accuracy | **CNN: 97.22%** vs **ANN: 95.25%** |
| Step 4 — RNN (GRU) | Time-series Regression | Melbourne Min Temps (3,650 days) | RMSE (°C) | **GRU: 2.314°C** vs **Naive: 2.486°C** |
| Step 5 — Transformers | NLP Inference (Zero-shot) | 5 India paragraphs, 10 QA, 5 masks, 3 prompts | QA Accuracy | **9/10 (90%)** |

## Repository Structure

```text
├── DeepLearning_Practical_Exam_SetC.ipynb   # Fully executed notebook (Steps 1–6)
├── ann_wine_model.h5                        # Saved Step 1 ANN model
├── cnn_mnist_model.h5                       # Saved Step 3 CNN model
├── rnn_temperature_model.h5                 # Saved Step 4 GRU model
├── outputs/                                 # Processed OpenCV images, 5x5 grid & face detections
├── summary_report.md                        # ~1-page results & reflection report
├── requirements.txt                         # Python dependencies
└── README.md                                # Project documentation
```

## How to Install & Run

1. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate        # On Windows: venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the notebook:**
   ```bash
   jupyter notebook DeepLearning_Practical_Exam_SetC.ipynb
   ```
   Or execute top-to-bottom from the CLI:
   ```bash
   python -m jupyter nbconvert --to notebook --execute --inplace DeepLearning_Practical_Exam_SetC.ipynb
   ```

## Video Walkthrough

- **Recorded Video (Face + Screen):** `PASTE_YOUR_GOOGLE_DRIVE_OR_YOUTUBE_UNLISTED_LINK_HERE`
  - Filename convention: `Practical_Exam_YourName_GRID.mp4`
