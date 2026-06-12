# 🛍️ Amazon Review Sentiment Classifier

A fine-tuned **DistilBERT** model deployed as an interactive Streamlit web app that classifies Amazon product reviews as Positive or Negative with confidence scores and inference latency.

## 📐 Architecture

```
Raw review text
      ↓
WordPiece Tokenisation
      ↓
DistilBERT encoder (66M params, distilled from BERT-base 110M)
      ↓
[CLS] token pooling
      ↓
Linear classifier head
      ↓
Softmax → {POSITIVE, NEGATIVE} + confidence score
```

**Model:** `distilbert-base-uncased-finetuned-sst-2-english` (HuggingFace)  
**Fine-tuned on:** SST-2 (Stanford Sentiment Treebank, 67K labelled sentences)  
**Accuracy on SST-2 test set:** ~91%

## 🚀 Run Locally

### 1. Clone and set up environment

```bash
git clone https://github.com/YOUR_USERNAME/amazon-sentiment-classifier
cd amazon-sentiment-classifier

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the app

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`

## ☁️ Deploy on Hugging Face Spaces (Free, 5 minutes)

1. Go to [huggingface.co/spaces](https://huggingface.co/spaces) → **Create new Space**
2. Choose **Streamlit** as the SDK
3. Upload `app.py` and `requirements.txt`
4. Space builds and deploys automatically — you get a public URL!

## 📊 Key Results

| Metric | Value |
|---|---|
| Model size | 66M parameters |
| SST-2 accuracy | ~91.3% |
| Avg. inference latency | ~80–120 ms (CPU) |
| Size vs BERT-base | 40% smaller |
| Speed vs BERT-base | ~2× faster |

## 🛠️ Tech Stack

- `transformers` — HuggingFace model + tokeniser
- `torch` — PyTorch inference backend
- `streamlit` — interactive web UI

## 📁 Project Structure

```
amazon-sentiment-classifier/
├── app.py              # Streamlit app
├── requirements.txt    # Dependencies
└── README.md
```

## 💡 What I Learned

- **Knowledge distillation**: DistilBERT uses teacher-student training to compress BERT by 40% while retaining 97% of performance — a core technique in production ML.
- **Transfer learning**: Fine-tuning a pre-trained transformer on a downstream classification task requires only a small labelled dataset and a linear head.
- **Deployment considerations**: Caching the model with `@st.cache_resource` prevents reloading on every request — critical for real latency numbers.
- **Tokenisation**: WordPiece handles OOV words by splitting into subwords, making the model robust to typos and informal language common in reviews.
