from pathlib import Path

import matplotlib.pyplot as plt
import torch
from tokenizers import Tokenizer

from config import get_config, latest_weights_file_path
from dataset import causal_mask
from model import build_transformer
plt.rcParams['font.family'] = 'Noto Sans'

SENTENCE = "How are you today?"   
LAYER = 0                         
HEAD = 0                         


def load_model_and_tokenizers(config):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer_src = Tokenizer.from_file(str(Path(config['tokenizer_file'].format(config['lang_src']))))
    tokenizer_tgt = Tokenizer.from_file(str(Path(config['tokenizer_file'].format(config['lang_tgt']))))

    model = build_transformer(
        tokenizer_src.get_vocab_size(),
        tokenizer_tgt.get_vocab_size(),
        config['seq_len'],
        config['seq_len'],
        d_model=config['d_model'],
    ).to(device)

    model_filename = latest_weights_file_path(config)
    if model_filename is None:
        raise FileNotFoundError(
            "No trained checkpoint found. Train the model first (python train.py)."
        )
    print(f"Loading checkpoint: {model_filename}")
    state = torch.load(model_filename, map_location=device)
    model.load_state_dict(state['model_state_dict'])
    model.eval()

    return model, tokenizer_src, tokenizer_tgt, device


def run_inference(model, tokenizer_src, tokenizer_tgt, sentence, config, device):
    seq_len = config['seq_len']
    sos_id = tokenizer_tgt.token_to_id('[SOS]')
    eos_id = tokenizer_tgt.token_to_id('[EOS]')
    pad_id_src = tokenizer_src.token_to_id('[PAD]')

    enc_ids = tokenizer_src.encode(sentence).ids
    if len(enc_ids) > seq_len - 2:
        raise ValueError(f"Sentence too long for seq_len={seq_len}, shorten it.")

    enc_input = torch.cat([
        torch.tensor([tokenizer_src.token_to_id('[SOS]')]),
        torch.tensor(enc_ids),
        torch.tensor([tokenizer_src.token_to_id('[EOS]')]),
        torch.tensor([pad_id_src] * (seq_len - len(enc_ids) - 2)),
    ]).unsqueeze(0).type(torch.int64).to(device)

    enc_mask = (enc_input != pad_id_src).unsqueeze(0).unsqueeze(0).int().to(device)

    with torch.no_grad():
        encoder_output = model.encode(enc_input, enc_mask)

        decoder_input = torch.empty(1, 1).fill_(sos_id).type_as(enc_input).to(device)
        for _ in range(seq_len - 1):
            dec_mask = causal_mask(decoder_input.size(1)).type_as(enc_mask).to(device)
            out = model.decode(decoder_input, encoder_output, enc_mask, dec_mask)
            prob = model.project(out[:, -1])
            _, next_word = torch.max(prob, dim=1)
            decoder_input = torch.cat(
                [decoder_input, torch.empty(1, 1).type_as(enc_input).fill_(next_word.item()).to(device)], dim=1
            )
            if next_word.item() == eos_id:
                break

    src_tokens = [tokenizer_src.id_to_token(i) for i in enc_input[0].tolist()]
    tgt_tokens = [tokenizer_tgt.id_to_token(i) for i in decoder_input[0].tolist()]
    if '[PAD]' in src_tokens:
        src_tokens = src_tokens[:src_tokens.index('[PAD]') + 1]  # keep up to [EOS]... [PAD] boundary
        src_tokens = [t for t in src_tokens if t != '[PAD]']

    return src_tokens, tgt_tokens


def plot_attention(attn, row_tokens, col_tokens, title, layer, head):
    matrix = attn[0, head, :len(row_tokens), :len(col_tokens)].detach().cpu().numpy()

    fig, ax = plt.subplots(figsize=(max(6, len(col_tokens) * 0.5), max(6, len(row_tokens) * 0.5)))
    im = ax.imshow(matrix, cmap='viridis')

    ax.set_xticks(range(len(col_tokens)))
    ax.set_xticklabels(col_tokens, rotation=90)
    ax.set_yticks(range(len(row_tokens)))
    ax.set_yticklabels(row_tokens)

    ax.set_title(f"{title} — Layer {layer}, Head {head}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()

    fname = f"{title.replace(' ', '_').lower()}_L{layer}_H{head}.png"
    plt.savefig(fname, dpi=150)
    plt.show()
    print(f"Saved: {fname}")


if __name__ == '__main__':
    config = get_config()
    model, tokenizer_src, tokenizer_tgt, device = load_model_and_tokenizers(config)

    src_tokens, tgt_tokens = run_inference(model, tokenizer_src, tokenizer_tgt, SENTENCE, config, device)
    print("Source tokens:   ", src_tokens)
    print("Predicted tokens:", tgt_tokens)

    # Encoder self-attention: source attending to source
    enc_attn = model.encoder.layers[LAYER].self_attention.attention_scores
    plot_attention(enc_attn, src_tokens, src_tokens, "Encoder Self-Attention", LAYER, HEAD)

    dec_attn = model.decoder.layers[LAYER].self_attention.attention_scores

    plot_attention(dec_attn, tgt_tokens, tgt_tokens, "Decoder Self-Attention", LAYER, HEAD)

    cross_attn = model.decoder.layers[LAYER].cross_attention.attention_scores

    plot_attention(cross_attn, tgt_tokens, src_tokens, "Cross-Attention", LAYER, HEAD)