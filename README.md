## Project Overview

The task is a scientific visual reasoning problem. Each example contains:

- an image
- a question
- multiple answer choices
- the correct answer label for train/validation data

The model receives the image, question, metadata, and answer choices, then predicts the best option number.

---

## Dataset

The dataset is not included directly in this GitHub repository because of file size and course/Kaggle restrictions.

Download the dataset from the Google Drive link below:

**Dataset Link:** `https://drive.google.com/drive/folders/18AGui-X_Zt6dy0STjKVT6XCYmrreftPk?usp=sharing`

After downloading, place the dataset in your Google Drive using the following structure:

```text
Final Kaggle Competition Deep Learning/
│
├── pixels-to-predictions/
│   ├── train.csv
│   ├── val.csv
│   ├── test.csv
│   ├── sample_submission.csv
│   └── images/
│       ├── train/
│       ├── val/
│       └── test/
│
└── Results/
```

---

## Model and Methodology

This project uses:

- **Base model:** `HuggingFaceTB/SmolVLM-500M-Instruct`
- **Fine-tuning method:** LoRA using PEFT
- **Quantization:** 4-bit loading with BitsAndBytes
- **Optimizer:** AdamW
- **Scheduler:** Cosine learning-rate schedule with warmup
- **Image size:** 224
- **Training strategy:** train-only validation mode or final train+validation mode
- **Inference strategy:** answer-choice scoring using model log probabilities

Instead of generating free-form answers, the notebook scores each answer choice and selects the option with the highest score. This is better suited for multiple-choice tasks because the prediction is forced to be one of the valid choices.

---

## Main Steps in the Notebook

1. Install required libraries.
2. Import packages and set random seeds.
3. Load train, validation, and test CSV files.
4. Parse answer choices from JSON strings.
5. Build the question prompt with metadata, question, and choices.
6. Load SmolVLM processor and model.
7. Apply LoRA configuration with PEFT.
8. Create PyTorch datasets and dataloaders.
9. Train the model using gradient accumulation.
10. Evaluate on validation data when `FINAL_RUN=False`.
11. Train on train + validation data when `FINAL_RUN=True`.
12. Run inference on the test set.
13. Save the final Kaggle submission file.

---

## How to Run

### 1. Clone this repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git
cd YOUR_REPOSITORY_NAME
```

### 2. Open the notebook in Google Colab

Upload or open the notebook in Google Colab.

### 3. Mount Google Drive

In Colab, run:

```python
from google.colab import drive
drive.mount('/content/drive')
```

### 4. Install dependencies

The notebook already contains the installation cell:

```python
!pip install -q \
    transformers==4.47.0 \
    peft==0.14.0 \
    bitsandbytes==0.45.5 \
    accelerate==1.3.0 \
    datasets \
    pillow \
    tqdm
```

You can also install dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 5. Check dataset path


The folder should contain:

```text
train.csv
val.csv
test.csv
sample_submission.csv
images/
```

### 6. Run validation first

Before the final run, use:

```python
FINAL_RUN = False
```

This trains only on the training data and evaluates on the validation data.

### 7. Run final training

After checking validation performance, set:

```python
FINAL_RUN = True
```

This trains on both train and validation data, then generates predictions for the test set.


## Important Configuration

The main configuration values are:

```python
MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"

IMG_SIZE     = 224
LORA_RANK    = 16
LORA_ALPHA   = 32
LORA_DROPOUT = 0.10

BATCH_SIZE   = 2
GRAD_ACCUM   = 8
NUM_EPOCHS   = 3
LR           = 7e-5
WARMUP_RATIO = 0.10
WEIGHT_DECAY = 0.05
MAX_SEQ_LEN  = 2048
PATIENCE     = 2
```

These values are selected to fit limited GPU environments such as Google Colab while keeping the number of trainable parameters low through LoRA.



## Author

**Deep Paghdal**

