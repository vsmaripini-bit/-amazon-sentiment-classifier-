import streamlit as st
from transformers import pipeline
import time

st.set_page_config(
    page_title="Amazon Review Sentiment Classifier",
    page_icon="🛍️",
    layout="centered",
)

st.markdown("""
<style>
    .main { background-color: #FAFAFA; }
    .stTextArea textarea { font-size: 15px; border-radius: 10px; }
    .result-box { padding: 20px 24px; border-radius: 12px; margin-top: 16px; font-size: 18px; font-weight: 600; }
    .positive { background-color: #D4EDDA; color: #155724; border: 1px solid #C3E6CB; }
    .negative { background-color: #F8D7DA; color: #721C24; border: 1px solid #F5C6CB; }
    .section-header { font-size: 13px; text-transform: uppercase; letter-spacing: 0.08em; color: #888; margin-bottom: 6px; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def load_model():
    return pipeline(
        "text-classification",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        return_all_scores=True,
        top_k=None,
    )

st.markdown("## 🛍️ Amazon Review Sentiment Classifier")
st.markdown(
    "Paste a product review below. The model — a fine-tuned **DistilBERT** — "
    "predicts whether the review is **positive** or **negative** and shows confidence scores."
)
st.divider()

review_input = st.text_area(
    "Review text",
    placeholder="e.g. 'The battery life is amazing and it arrived two days early. Highly recommend!'",
    height=130,
)

with st.expander("🔀 Try batch examples"):
    examples = [
        "Absolutely love this product. Works exactly as described and the build quality is superb.",
        "Stopped working after a week. Terrible quality, complete waste of money.",
        "It's okay. Nothing special but does the job. Delivery was fast though.",
        "The worst purchase I've ever made. Broke on first use and customer service was useless.",
        "Great value for money! A bit small but the price makes up for it.",
    ]
    selected = st.radio("Pick an example →", examples, index=None)
    if selected:
        review_input = selected

if st.button("Analyse sentiment", type="primary", use_container_width=True):
    if not review_input.strip():
        st.warning("Please enter a review first.")
    else:
        with st.spinner("Running DistilBERT inference…"):
            classifier = load_model()
            t0 = time.perf_counter()
            raw = classifier(review_input[:512])
            latency_ms = (time.perf_counter() - t0) * 1000

        # Flatten any nesting: could be [{..}] or [[{..}]]
        flat = raw[0] if isinstance(raw[0], list) else raw
        score_map = {s["label"]: s["score"] for s in flat}

        pos_score = score_map.get("POSITIVE", 0)
        neg_score = score_map.get("NEGATIVE", 0)
        label = "POSITIVE" if pos_score >= neg_score else "NEGATIVE"
        confidence = max(pos_score, neg_score)

        emoji = "✅" if label == "POSITIVE" else "❌"
        css_class = "positive" if label == "POSITIVE" else "negative"
        st.markdown(
            f'<div class="result-box {css_class}">'
            f'{emoji} &nbsp; <b>{label}</b> &nbsp;·&nbsp; {confidence:.1%} confidence'
            f'</div>',
            unsafe_allow_html=True,
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown('<p class="section-header">Positive score</p>', unsafe_allow_html=True)
            st.progress(pos_score)
            st.caption(f"{pos_score:.1%}")
        with col2:
            st.markdown('<p class="section-header">Negative score</p>', unsafe_allow_html=True)
            st.progress(neg_score)
            st.caption(f"{neg_score:.1%}")
        with col3:
            st.markdown('<p class="section-header">Inference latency</p>', unsafe_allow_html=True)
            st.metric("", f"{latency_ms:.0f} ms")

        word_count = len(review_input.split())
        st.caption(f"Input: {word_count} words · Model: distilbert-base-uncased-finetuned-sst-2-english")

st.divider()
with st.expander("📐 Model & architecture details"):
    st.markdown("""
**Model:** `distilbert-base-uncased-finetuned-sst-2-english`  
**Base architecture:** DistilBERT — a distilled version of BERT (40% smaller, 60% faster, retains 97% of BERT's performance)  
**Fine-tuned on:** Stanford Sentiment Treebank v2 (SST-2) — 67K sentence-level sentiment labels  
**Task:** Binary text classification (Positive / Negative)  

**Pipeline:**
```
Raw text → Tokenisation (WordPiece) → DistilBERT encoder
→ [CLS] pooling → Linear classifier → Softmax → label + confidence
```
    """)
