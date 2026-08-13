# Transformer From Scratch (English → Hindi)

A from-scratch PyTorch implementation of the Transformer architecture (Vaswani et al., "Attention Is All You Need"), trained for English→Hindi translation on the [Helsinki-NLP/opus-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100) dataset.

## Architecture

- Full encoder-decoder Transformer built from scratch: multi-head attention, sinusoidal positional encoding, layer normalization, residual connections, feed-forward blocks.
- `d_model=512`, 6 encoder/decoder layers, 8 attention heads, `seq_len=350`.
- WordLevel tokenizers trained per-language via Hugging Face `tokenizers`.

## Files

- `model.py` — Transformer architecture.
- `dataset.py` — bilingual dataset wrapper, causal masking.
- `config.py` — hyperparameters and checkpoint/tokenizer path config (auto-detects Colab and redirects paths to Google Drive for persistence across sessions).
- `train.py` — training loop, validation (CER/WER/BLEU via `torchmetrics`), checkpointing.
- `visualization.py` — loads a trained checkpoint and plots encoder self-attention, decoder self-attention, and cross-attention heatmaps.

## Running

```bash
pip install -r requirements.txt
python train.py
```

On Google Colab, `config.py`/`train.py` automatically mount Google Drive and save checkpoints/tokenizers/logs under `/content/drive/MyDrive/transformer_project/` so training survives runtime disconnects and resumes from the latest checkpoint automatically.

## Results

Trained for 20 epochs (14,080 steps, batch size 32) on a 25,000-sentence-pair subset of `opus-100` en-hi.

| Metric | Final value |
|---|---|
| `train_loss` | 2.40 (smoothed 2.20) |
| `validation_cer` | 0.82 |
| `validation_wer` | 1.50 |
| `validation_bleu` | 0.00 |

Training loss decreases steadily and the decoder's causal masking is verified correct via the attention heatmaps below, but validation metrics show the model has not yet learned to produce fluent Hindi translations — BLEU near 0 and WER over 100% indicate output that doesn't closely match the reference translations. This is a common outcome when training a from-scratch Transformer on a relatively small subset of a low-resource-ish language pair; more training data/epochs would likely be needed to see meaningful translation quality.

### Attention visualization

![Encoder Self-Attention](results/encoder_self-attention_L0_H0.png)
![Decoder Self-Attention](results/decoder_self-attention_L0_H0.png)
![Cross-Attention](results/cross-attention_L0_H0.png)

The decoder self-attention plot confirms the causal mask is working correctly (upper-right triangle stays at zero attention, i.e. no token attends to future tokens).
