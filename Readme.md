# 📰 Multi-Modal Fake News Detection using HAMMER++

> A deep learning pipeline that detects fake news using both textual and visual content, powered by the HAMMER++ multi-modal transformer.

---

## 📌 Overview

This project aims to detect fake news articles by leveraging both text and image modalities. It uses the powerful [HAMMER++](https://arxiv.org/abs/2310.03203) architecture, which performs hierarchical attention across modalities. Weights & Biases is used for experiment tracking, and the model is trained and validated on real-world fake news datasets like BoomLive and AltNews.

---

## 🧠 Model Architecture

- **Backbone**: HAMMER++
- **Input**: Text (e.g., headline, content) + Image (e.g., article/post image)
- **Embedding**: ViT & BERT
- **Training losses**:
  - Classification Loss
  - Grounding Loss (optional, currently disabled)
- **Framework**: PyTorch, HuggingFace Transformers

---

## 🔍 Key Results

| Metric            | Validation | Test       |
| ----------------- | ---------- | ---------- |
| Accuracy          | 81.48%     | 80.87%     |
| F1-Score          | 81.46%     | 80.77%     |
| AUC-ROC           | 89.12%     | 91.78%     |
| Precision         | 81.47%     | 81.12%     |
| Recall            | 81.48%     | 80.87%     |
| Best Val F1-Score | **81.96%** | -          |
| Epochs Trained    | 8          | 8450 steps |

> 🔗 [View Full W&B Logs](https://wandb.ai/mansidakhalee-indian-institute-of-information-technology/hammer-plus-plus-fake-news/runs/6rqu13wo)

---

## 🗂️ Folder Structure

Fake_News_Detection/
│
├── data/ # Input datasets (BoomLive, AltNews, etc.)
├── models/ # HAMMER++ model code
├── utils/ # logger.py, visualization.py
├── logs/ # Training logs
├── train.py # Main training script
├── eval.py # Evaluation script
├── generate_report.py # Metric reports
├── wandb/ # W&B run metadata
├── requirements.txt
└── README.md

---

## 🚀 Setup & Training

### Prerequisites

- **Python 3.9+** installed on your system
  - [Download Python](https://www.python.org/downloads/)
  - ⚠️ During installation, check **"Add Python to PATH"**
- **Git** (for cloning the repository)

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/Fake_News_Detection.git
cd Fake_News_Detection
```

### 2. Create Virtual Environment

Open PowerShell and run:

```powershell
python -m venv venv
```

### 3. Activate Virtual Environment

```powershell
# For Windows PowerShell
.\venv\Scripts\Activate.ps1

# If you get permission error, run this first:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

After activation, you should see `(venv)` at the start of your terminal line.

### 4. Install Dependencies

```powershell
pip install -r requirements.txt
```

⏱️ This takes 5-15 minutes (it downloads PyTorch and ML libraries).

### 5. Check GPU (Optional but Recommended)

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

- **True** = GPU available (faster training)
- **False** = Will use CPU (slower but works)

### 6. Run the Training Script

Make sure you're in the virtual environment, then run:

```powershell
python src/train.py
```

You should see:

- ✅ Progress bars for training epochs
- ✅ Loss and accuracy metrics printing
- ✅ Logs saved to W&B (if configured)

### 7. Run Tests (Optional)

```powershell
python src/test_data.py
```

---

## 🐛 Troubleshooting

| Issue                  | Solution                                                                                    |
| ---------------------- | ------------------------------------------------------------------------------------------- |
| `Python was not found` | Install Python from [python.org](https://www.python.org/downloads/) and check "Add to PATH" |
| `(venv) not showing`   | Run: `.\venv\Scripts\Activate.ps1`                                                          |
| `permission denied`    | Run: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`                 |
| `ModuleNotFoundError`  | Make sure virtual environment is activated: `.\venv\Scripts\Activate.ps1`                   |
| `CUDA out of memory`   | Edit `src/train.py` and reduce `batch_size` (line ~200)                                     |

---

## 📊 Training Details

The training script (`src/train.py`) includes:

- Multi-modal learning (text + image)
- W&B experiment tracking
- Early stopping to prevent overfitting
- Image augmentation for regularization
- Metrics: Accuracy, F1-Score, Precision, Recall, AUC-ROC

## 🛠 Features

✅ Dual-modality input (text + image)

✅ Fine-tuned HAMMER++ model

✅ W&B integration for tracking and visualization

✅ Precision-recall balanced output

⏳ Grounding module placeholder (planned for manipulation localization)

📈 Visualizations
Visit WandB Dashboard to view:

Loss & Accuracy curves

Precision-Recall & ROC curves

Per-class evaluation

🧪 Dataset Sources
BoomLive Fake News Dataset

AltNews Public Dataset

Indian Kanoon JSON

COVID-19 WHO Reports

📦 Future Work
🔍 Add grounding-based manipulation localization

📱 Deploy as a FastAPI/Streamlit tool

🌐 Ingest real-time data from Reddit, BoomLive, Twitter

👩‍💻 Authors
Mansi Dakhale
Deepika Vishwakarma
Soumita Chatterjee
Master's in AI & ML, IIIT Lucknow
GitHub • LinkedIn
