# اردو ترجمان · UrduTarjuman
> Sequence-to-sequence Urdu chatbot — custom Transformer built from scratch in PyTorch, no pretrained weights

[![Live Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit)](https://urduchatbotgit-qlfcvxtwcx4au9e3fm8n6b.streamlit.app/)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![No Pretrained Weights](https://img.shields.io/badge/weights-trained%20from%20scratch-8B5CF6)

---

## What it is

UrduTarjuman is a sequence-to-sequence chatbot for Urdu built entirely from scratch — no HuggingFace, no pretrained weights, no external language model. The full Transformer (encoder + decoder, multi-head self-attention, cross-attention, positional encoding, feed-forward sublayers) is implemented in raw PyTorch and served via Streamlit. Input goes through Urdu-specific text normalisation and a custom vocabulary before the model decodes greedily, token by token.

---

## Model config

| Parameter | Value | Note |
|-----------|-------|------|
| `EMBED_DIM` | 256 | shared src/tgt embedding dimension |
| `NUM_HEADS` | 2 | head dim = 256 ÷ 2 = 128 |
| `ENC_LAYERS` | 2 | stacked encoder layers |
| `DEC_LAYERS` | 2 | stacked decoder layers |
| `FFN_DIM` | 512 | inner feed-forward dimension |
| `DROPOUT` | 0.1 | applied after every sublayer, before residual add |
| `MAX_LEN` | 64 | encoder input + decoder output both capped here |

> **These constants must exactly match the values used during training.** Mismatches will cause silent shape errors or garbage output.

---

## Architecture

### Encoder layer (×2)
```
x → MultiHeadAttention(q=x, k=x, v=x, mask=src_padding_mask)
  → Dropout → residual add → LayerNorm(256)
  → FeedForward(256→512→ReLU→256)
  → Dropout → residual add → LayerNorm(256)
```

### Decoder layer (×2)
```
x → MultiHeadAttention(q=x, k=x, v=x, mask=causal_mask)      [masked self-attn]
  → Dropout → residual add → LayerNorm(256)
  → MultiHeadAttention(q=x, k=enc_out, v=enc_out, mask=src_mask) [cross-attn]
  → Dropout → residual add → LayerNorm(256)
  → FeedForward(256→512→ReLU→256)
  → Dropout → residual add → LayerNorm(256)
```

### MultiHeadAttention
Projects Q, K, V via independent `nn.Linear(256, 256)` layers. Reshapes to `(B, heads, seq, 128)`, computes scaled dot-product attention divided by `√128`, fills `~mask` positions with `-inf`, softmaxes, multiplies by V, and projects back. Mask dimensionality is handled dynamically: 2D masks get two unsqueezes, 3D masks get one, and the mask is trimmed to match the attention map size if needed.

### Positional encoding
Classic sinusoidal PE (Vaswani et al., 2017). Precomputed for up to 5000 positions, registered as a non-trainable buffer. Even indices use `sin`, odd indices use `cos`. Added to the embedding (scaled by `√256 = 16`) in both encoder and decoder input paths.

---

## Masking strategy

| Mask | Construction | Shape | Used in |
|------|-------------|-------|---------|
| Source padding mask | `(src != 0)` | `(B, 1, 1, src_len)` | Encoder self-attn, decoder cross-attn |
| Target causal mask | `tril(ones(tgt_len, tgt_len))` AND target padding | `(B, 1, tgt_len, tgt_len)` | Decoder self-attn |

PAD index is 0 — `(src != 0)` relies on `<pad>` being assigned index 0 in the vocabulary.

---

## Urdu text normalisation

Applied in `normalize_urdu()` before tokenisation:

1. **Strip diacritics** — removes harakat and Quranic marks (`\u0610–\u061A`, `\u064B–\u065F`, `\u0670`, `\u06D6–\u06ED`)
2. **Alef normalisation** — `إ أ آ` → `ا`
3. **Ye normalisation** — `ي ى` → `ی`
4. **Waw normalisation** — `ؤ` → `و`
5. **Collapse whitespace** — multiple spaces → single space, strip

Then `simple_tokenize()` inserts spaces around punctuation (`،  ۔  ؟  !  ,  :  ؛  .  ?  !  (  )  —  -  " " " ' « »`) before splitting on whitespace.

---

## Vocabulary

Loaded from `vocab.json`:
```json
{
  "word2idx": { "<pad>": 0, "<sos>": 1, "<eos>": 2, "<unk>": 3, ... },
  "idx2word": { "0": "<pad>", "1": "<sos>", "2": "<eos>", "3": "<unk>", ... }
}
```

`Vocab.encode()` prepends `<sos>`, appends `<eos>`, truncates to `MAX_LEN - 1` before EOS, and right-pads to exactly 64 tokens. Unknown tokens silently fall back to `<unk>`.

---

## Greedy decoding

```
1. encode(src, src_padding_mask)  →  memory  (frozen)
2. ys = [<sos>]
3. loop up to max_len=50 steps:
     rebuild causal_mask for len(ys)
     dec_out = decode(ys, memory, src_mask, causal_mask)
     logits  = fc(dec_out[:, -1])          # only last position
     next    = argmax(logits)
     ys.append(next)
     if next == <eos>: break
4. strip <sos>, stop at <eos>, join remaining idx2word tokens
```

Entire forward pass runs under `torch.no_grad()`. Causal mask is rebuilt every step so shape always matches the current `ys` length.

---

## Model loading

```python
model, vocab = load_model_and_vocab(
    model_path="checkpoint.pth",   # must contain key "model_state_dict"
    vocab_path="vocab.json",
    device="cpu"
)
```

Instantiates `SimpleTransformer(vocab_size)` fresh, loads state dict with `map_location=device`, sets `.eval()`. No internet access required at runtime.

---

## Project structure

```
.
├── model.py            # Transformer definition, Vocab, greedy decode, loader
├── app.py              # Streamlit chat UI
├── vocab.json          # {"word2idx": {...}, "idx2word": {...}}
├── checkpoint.pth      # {"model_state_dict": state_dict}
└── requirements.txt    # torch, streamlit  (no transformers)
```

---

## Run locally

```bash
git clone https://github.com/your-username/urdu-tarjuman
cd urdu-tarjuman
pip install torch streamlit
streamlit run app.py
```

Ensure `vocab.json` and `checkpoint.pth` are in the project root, or update the paths passed to `load_model_and_vocab` inside `app.py`.

---

## Key design decisions

**No external NLP library** — tokenisation, normalisation, vocabulary, and the entire Transformer stack are hand-written. The only runtime dependencies are PyTorch and Streamlit.

**Urdu-aware preprocessing** — four normalisation rules reduce vocabulary fragmentation from Arabic-script variants (alef, ye, waw, diacritics) before tokenisation. This is critical for low-resource Urdu corpora where the same word can appear in multiple Unicode forms.

**Shared embedding table** — encoder and decoder share a single `nn.Embedding`. The same token always maps to the same vector regardless of whether it appears on the source or target side.

**Dynamic causal mask** — rebuilt at every decode step to match the current output sequence length, avoiding shape mismatches during autoregressive generation.
