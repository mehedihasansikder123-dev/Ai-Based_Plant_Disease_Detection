# AI-Based Plant Disease Detection

An end-to-end deep learning project for detecting plant diseases from leaf images. The project compares four models—**Custom CNN, MobileNetV2, ResNet50, and EfficientNetB0**—on a dataset of **35,725 images across 23 disease classes**.

The complete training, evaluation, visualization, and model-comparison workflow is available in the Kaggle notebook:

- **Kaggle Notebook:** [AI-Based Plant Disease Detection](https://www.kaggle.com/code/lingkonbiswas/ai-based-plant-disease-detection/notebook)
- **Kaggle Input / Dataset:** [View Dataset](https://www.kaggle.com/code/lingkonbiswas/ai-based-plant-disease-detection/input)
- **Kaggle Output / Artifacts:** [View Output](https://www.kaggle.com/code/lingkonbiswas/ai-based-plant-disease-detection/output)

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Highlights](#key-highlights)
- [Dataset](#dataset)
- [Models](#models)
- [Methodology](#methodology)
- [Results](#results)
- [Project Structure](#project-structure)
- [Kaggle Output Files](#kaggle-output-files)
- [How to Run](#how-to-run)
- [Requirements](#requirements)
- [Important Notes](#important-notes)
- [Future Improvements](#future-improvements)
- [Author](#author)
- [License](#license)

---

## Project Overview

Plant diseases can significantly reduce crop yield and quality. Manual diagnosis is often time-consuming and may require expert knowledge.

This project uses computer vision and deep learning to classify plant leaf images into healthy or disease-specific categories. It provides a complete experimental workflow, including:

1. Dataset exploration and visualization
2. Class imbalance analysis
3. Image preprocessing and augmentation
4. Stratified train/validation/test splitting
5. TensorFlow data pipeline construction
6. Training and evaluation of four deep learning models
7. Classification reports and confusion matrices
8. Final model comparison and artifact generation

The best-performing model in this experiment is the **Custom CNN**, achieving **95.80% test accuracy**.

---

## Key Highlights

- **35,725 images** across **23 plant disease classes**
- **5 crop groups:** Apple, Corn, Pepper, Potato, and Tomato
- **70% / 15% / 15%** stratified train/validation/test split
- **25,007 training images**
- **5,359 validation images**
- **5,359 test images**
- Four models trained and compared under the same configuration
- Comprehensive evaluation using accuracy, precision, recall, F1-score, classification reports, and confusion matrices
- Reproducible training with a fixed random seed
- Automated model checkpointing, early stopping, learning-rate reduction, and CSV logging

---

## Dataset

The project uses the **Plant Disease Detection** dataset attached to the Kaggle notebook.

- **Original image size:** 256 × 256
- **Model input size:** 224 × 224
- **Image type:** RGB JPEG
- **Total classes:** 23
- **Total images:** 35,725

### Class Distribution by Crop

| Crop | Classes |
|---|---|
| Apple | Apple scab, Black rot, Cedar apple rust, Healthy |
| Corn | Cercospora leaf spot / Gray leaf spot, Common rust, Northern Leaf Blight, Healthy |
| Pepper | Bacterial spot, Healthy |
| Potato | Early blight, Late blight, Healthy |
| Tomato | Bacterial spot, Early blight, Late blight, Leaf Mold, Septoria leaf spot, Spider mites, Target Spot, Yellow Leaf Curl Virus, Mosaic virus, Healthy |

### Dataset Imbalance

The dataset is not perfectly balanced:

- **Largest class:** 3,208 images
- **Smallest class:** 152 images
- **Maximum-to-minimum ratio:** approximately **21.11:1**
- **Coefficient of variation:** approximately **41.71%**

The notebook includes detailed class-distribution and imbalance visualizations.

---

## Models

The following architectures are implemented and evaluated:

### 1. Custom CNN

A convolutional neural network built from scratch with:

- Four convolutional blocks
- Batch normalization
- Max pooling
- Global average pooling
- Dense classification head
- Dropout regularization

### 2. MobileNetV2

- ImageNet pretrained backbone
- Frozen base layers
- Global average pooling
- Dropout
- Custom 23-class softmax classifier

### 3. ResNet50

- ImageNet pretrained ResNet50 backbone
- Frozen base layers
- ResNet-specific preprocessing
- Global average pooling
- Dropout
- Custom 23-class softmax classifier

### 4. EfficientNetB0

- ImageNet pretrained EfficientNetB0 backbone
- Frozen base layers
- Global average pooling
- Dropout
- Custom 23-class softmax classifier

---

## Methodology

### 1. Exploratory Data Analysis

The notebook performs:

- Dataset verification
- Class-count analysis
- Class-distribution bar charts
- Imbalance analysis
- Sample image visualization
- Image dimension and color-mode analysis

### 2. Image Preprocessing

- Images are loaded as RGB
- Images are resized to **224 × 224**
- Pixel values are normalized according to the selected model
- Data augmentation is applied during training:
  - Horizontal flip
  - Random rotation
  - Random zoom
  - Random contrast for the shared augmentation pipeline

### 3. Dataset Splitting

A stratified split is used to preserve class proportions:

| Split | Images |
|---|---:|
| Training | 25,007 |
| Validation | 5,359 |
| Testing | 5,359 |

### 4. TensorFlow Data Pipeline

The project uses `tf.data` for efficient input loading:

- File reading
- Image decoding
- Resizing
- Normalization
- Batching
- Shuffling for training
- Prefetching with `tf.data.AUTOTUNE`

### 5. Training Configuration

| Parameter | Value |
|---|---|
| Image size | 224 × 224 |
| Batch size | 32 |
| Epochs | 10 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Loss function | Sparse categorical crossentropy |
| Random seed | 42 |

Training callbacks include:

- Early stopping
- Best-model checkpointing
- Learning-rate reduction on plateau
- CSV training-history logging

### 6. Evaluation

Each model is evaluated on the held-out test set using:

- Accuracy
- Weighted precision
- Weighted recall
- Weighted F1-score
- Per-class classification report
- Confusion matrix

---

## Results

The following results are from the attached Kaggle run. Precision, recall, and F1-score are weighted averages.

| Model | Test Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| **Custom CNN** | **95.80%** | **95.92%** | **95.80%** | **95.75%** |
| ResNet50 | 92.57% | 93.26% | 92.57% | 92.53% |
| MobileNetV2 | 89.74% | 90.10% | 89.74% | 89.42% |
| EfficientNetB0 | 89.44% | 90.31% | 89.44% | 89.26% |

### Best Model

**Custom CNN** achieved the highest test accuracy and F1-score:

- **Test Accuracy:** 95.80%
- **Test F1-Score:** 95.75%

The notebook saves a final comparison table and accuracy graph in the Kaggle output directory.

---

## Project Structure

The GitHub repository is intended to contain the code and documentation only:

```text
plant-disease-detection/
├── plant_disease_detection.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

The dataset, trained models, reports, graphs, and backup archive remain in the Kaggle environment.

---

## Kaggle Output Files

The Kaggle notebook generates the following artifacts under:

```text
/kaggle/working/Trained_Models/
```

### Trained Models

```text
custom_cnn_best.keras
mobilenetv2_best.keras
resnet50_best.keras
efficientnetb0_best.keras
```

### Reports and Results

```text
custom_cnn_test_results.csv
mobilenetv2_test_results.csv
resnet50_test_results.csv
efficientnetb0_test_results.csv
final_model_comparison.csv
```

### Visualizations

```text
custom_cnn_training_graphs.png
mobilenetv2_training_graphs.png
resnet50_training_graphs.png
efficientnetb0_training_graphs.png
custom_cnn_confusion_matrix.png
mobilenetv2_confusion_matrix.png
resnet50_confusion_matrix.png
efficientnetb0_confusion_matrix.png
final_accuracy_comparison.png
```

### Backup

```text
Plant_Disease_Detection_Backup.zip
```

All generated files are available from the [Kaggle Output page](https://www.kaggle.com/code/lingkonbiswas/ai-based-plant-disease-detection/output).

---

## How to Run

### Option 1: Run on Kaggle — Recommended

1. Open the [Kaggle notebook](https://www.kaggle.com/code/lingkonbiswas/ai-based-plant-disease-detection/notebook).
2. Ensure the dataset is attached to the notebook.
3. Enable GPU acceleration if available.
4. Run all cells sequentially.

The notebook is already configured for the Kaggle environment and uses paths such as:

```python
DATASET_PATH = "/kaggle/input/datasets/karagwaanntreasure/plant-disease-detection/Dataset"
MODEL_DIR = "/kaggle/working/Trained_Models"
```

### Option 2: Run Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/YOUR_USERNAME/plant-disease-detection.git
   cd plant-disease-detection
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Download the dataset from Kaggle and update `DATASET_PATH` in the notebook.

4. Open the notebook:

   ```bash
   jupyter notebook plant_disease_detection.ipynb
   ```

5. Run all cells.

> Local training is computationally intensive. A CUDA-compatible GPU is strongly recommended.

---

## Requirements

- Python 3.10 or later
- TensorFlow 2.21
- NumPy
- pandas
- scikit-learn
- Matplotlib
- Seaborn
- Pillow
- Jupyter Notebook

The exact environment used for the Kaggle run can be reproduced by installing the packages listed in `requirements.txt`.

---

## Important Notes

- The dataset is **not included** in the GitHub repository because of its size.
- Trained model files and generated reports are **not included** in the repository.
- These artifacts remain available through the [Kaggle Output page](https://www.kaggle.com/code/lingkonbiswas/ai-based-plant-disease-detection/output).
- The notebook uses Kaggle-specific absolute paths. Update these paths before running locally.
- The reported results are based on the provided dataset split and training configuration.

---

## Future Improvements

- Fine-tune pretrained backbone layers instead of keeping them frozen
- Address class imbalance with class weights or targeted augmentation
- Add Grad-CAM visualizations for model explainability
- Evaluate additional architectures such as Vision Transformers
- Deploy the best model using Streamlit, Flask, or FastAPI
- Add inference scripts for single-image prediction
- Expand the dataset with field images and additional plant species

---

## Author

**Lingkon Biswas**

- Kaggle Profile: [@lingkonbiswas](https://www.kaggle.com/lingkonbiswas)
- Kaggle Notebook: [AI-Based Plant Disease Detection](https://www.kaggle.com/code/lingkonbiswas/ai-based-plant-disease-detection/notebook)

---

## License

This project is released under the **Apache License 2.0**.

See the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) for details.
