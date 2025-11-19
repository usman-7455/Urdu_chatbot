import torch
import streamlit as st
from huggingface_hub import hf_hub_download
from model import load_model_and_vocab, normalize_urdu, simple_tokenize, greedy_decode

# =====================================================
# 🚀 Load model and vocab from Hugging Face Hub
# =====================================================
@st.cache_resource
def get_model():
    repo_id = "zentom/urdu"  # Your Hugging Face model repo
    
    model_path = hf_hub_download(repo_id=repo_id, filename="best_transformer_urdu.pth")
    vocab_path = hf_hub_download(repo_id=repo_id, filename="vocab_urdu.json")

    model, vocab = load_model_and_vocab(model_path, vocab_path, device="cpu")
    return model, vocab


# =====================================================
# 🗣️ Streamlit Urdu Chatbot Interface
# =====================================================
st.set_page_config(page_title="Urdu Chatbot", layout="centered")
st.title("🤖 Urdu Chatbot")
st.caption("یہ چیٹ بوٹ اردو زبان میں تربیت یافتہ ٹرانسفارمر ماڈل استعمال کرتا ہے۔")

# Session State to store rating
if "rating" not in st.session_state:
    st.session_state.rating = 0

# User Input Box
user_input = st.text_input("آپ کا پیغام:", placeholder="یہاں اپنا پیغام لکھیں...")

# When user sends a message
if user_input:
    model, vocab = get_model()
    norm_text = normalize_urdu(user_input)
    tokens = simple_tokenize(norm_text)
    src = torch.tensor([vocab.encode(tokens)])
    
    response = greedy_decode(model, src, vocab)
    st.write("**بوٹ:**", response)

    st.markdown("---")
    st.subheader("🌟 چیٹ بوٹ کو ریٹنگ دیں:")

    # Star Rating
    col1, col2, col3, col4, col5 = st.columns(5)

    if col1.button("⭐"):
        st.session_state.rating = 1
    if col2.button("⭐⭐"):
        st.session_state.rating = 2
    if col3.button("⭐⭐⭐"):
        st.session_state.rating = 3
    if col4.button("⭐⭐⭐⭐"):
        st.session_state.rating = 4
    if col5.button("⭐⭐⭐⭐⭐"):
        st.session_state.rating = 5

    # Display selected rating
    if st.session_state.rating > 0:
        st.success(f"آپ نے {st.session_state.rating} ⭐ ریٹنگ دی۔ شکریہ! 🙌")
