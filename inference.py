import math
from pathlib import Path
import torch
import torch.nn as nn
from tokenizers import Tokenizer


# === Transformer Components (unchanged core) ===

def get_default_config():
    return {
        "max_src_len": 2048,
        "max_tgt_len": 512,
        "dropout": 0.1,
        "d_model": 512,
        "d_ff": 2048,
        "num_heads": 8,
        "num_layers": 6,
    }


class LayerNormalization(nn.Module):
    def __init__(self, eps: float = 10 ** -6):
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        return self.alpha * (x - mean) / (std + self.eps) + self.bias


class ResidualConnection(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization()

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


class InputEmbeddings(nn.Module):
    def __init__(self, d_model_size: int, vocab_size: int):
        super().__init__()
        self.d_model_size = d_model_size
        self.embeddings = nn.Embedding(vocab_size, d_model_size)

    def forward(self, x):
        return self.embeddings(x) * math.sqrt(self.d_model_size)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model_size: int, seq_len: int, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        positional_encoding = torch.zeros(seq_len, d_model_size)
        positions = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model_size, 2).float() * (-math.log(100000.0) / d_model_size))
        positional_encoding[:, 0::2] = torch.sin(positions * div_term)
        positional_encoding[:, 1::2] = torch.cos(positions * div_term)
        positional_encoding = positional_encoding.unsqueeze(0)
        self.register_buffer("pe", positional_encoding)

    def forward(self, x):
        x = x + self.pe[:, : x.shape[1], :].requires_grad_(False)
        return self.dropout(x)


class MultiHeadAttentionNetwork(nn.Module):
    def __init__(self, d_model_size: int, h: int, dropout: float):
        super().__init__()
        assert d_model_size % h == 0
        self.h = h
        self.dk = d_model_size // h
        self.wq = nn.Linear(d_model_size, d_model_size)
        self.wk = nn.Linear(d_model_size, d_model_size)
        self.wv = nn.Linear(d_model_size, d_model_size)
        self.wo = nn.Linear(d_model_size, d_model_size)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(query, key, value, mask, dropout: nn.Dropout):
        d_k = query.shape[-1]
        scores = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores.masked_fill_(mask == 0, -1e9)
        scores = scores.softmax(dim=-1)
        if dropout is not None:
            scores = dropout(scores)
        return (scores @ value), scores

    def forward(self, q, k, v, mask):
        query = self.wq(q)
        key = self.wk(k)
        value = self.wv(v)
        query = query.view(query.shape[0], query.shape[1], self.h, self.dk).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.h, self.dk).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.dk).transpose(1, 2)
        x, _ = self.attention(query, key, value, mask, self.dropout)
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h * self.dk)
        return self.wo(x)


class FeedForwardNetwork(nn.Module):
    def __init__(self, d_model_size: int, d_ff: int, dropout: float):
        super().__init__()
        self.linear_layer_1 = nn.Linear(d_model_size, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear_layer_2 = nn.Linear(d_ff, d_model_size)

    def forward(self, x):
        return self.linear_layer_2(self.dropout(torch.relu(self.linear_layer_1(x))))


class ProjectionLayer(nn.Module):
    def __init__(self, d_model_size: int, vocab_size: int):
        super().__init__()
        self.proj = nn.Linear(d_model_size, vocab_size)

    def forward(self, x):
        return torch.log_softmax(self.proj(x), dim=-1)


class EncoderBlock(nn.Module):
    def __init__(self, self_attention_block, feed_forward_block, dropout):
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connection = nn.ModuleList([ResidualConnection(dropout) for _ in range(2)])

    def forward(self, x, src_mask):
        x = self.residual_connection[0](x, lambda x: self.self_attention_block(x, x, x, src_mask))
        x = self.residual_connection[1](x, self.feed_forward_block)
        return x


class Encoder(nn.Module):
    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()

    def forward(self, x, src_mask):
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)


class DecoderBlock(nn.Module):
    def __init__(self, self_attention_block, cross_attention_block, feed_forward_block, dropout):
        super().__init__()
        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block
        self.feed_forward_network = feed_forward_block
        self.residual_connection = nn.ModuleList([ResidualConnection(dropout) for _ in range(3)])

    def forward(self, x, encoder_output, src_mask, target_mask):
        x = self.residual_connection[0](x, lambda x: self.self_attention_block(x, x, x, target_mask))
        x = self.residual_connection[1](x, lambda x: self.cross_attention_block(x, encoder_output, encoder_output, src_mask))
        x = self.residual_connection[2](x, self.feed_forward_network)
        return x


class Decoder(nn.Module):
    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()

    def forward(self, x, encoder_output, src_mask, target_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, target_mask)
        return self.norm(x)


class Transformer(nn.Module):
    def __init__(self, encoder, decoder, src_embed, target_embed, src_pos, target_pos, projection_layer):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_emb = src_embed
        self.target_emb = target_embed
        self.src_pos = src_pos
        self.target_pos = target_pos
        self.projection_layer = projection_layer

    def encode(self, src, src_mask):
        src = self.src_pos(self.src_emb(src))
        return self.encoder(src, src_mask)

    def decode(self, encoder_output, src_mask, target, target_mask):
        target = self.target_pos(self.target_emb(target))
        return self.decoder(target, encoder_output, src_mask, target_mask)

    def project(self, x):
        return self.projection_layer(x)


# === Utility Functions ===

def build_transformer(src_vocab_size, target_vocab_size, src_seq_len, target_seq_len, d_model_size=512, d_ff=2048, h=8, dropout=0.1, n=6):
    src_embed = InputEmbeddings(d_model_size, src_vocab_size)
    tgt_embed = InputEmbeddings(d_model_size, target_vocab_size)
    src_pos = PositionalEncoding(d_model_size, src_seq_len, dropout)
    tgt_pos = PositionalEncoding(d_model_size, target_seq_len, dropout)

    encoder_layers = nn.ModuleList([
        EncoderBlock(MultiHeadAttentionNetwork(d_model_size, h, dropout), FeedForwardNetwork(d_model_size, d_ff, dropout), dropout)
        for _ in range(n)
    ])
    decoder_layers = nn.ModuleList([
        DecoderBlock(MultiHeadAttentionNetwork(d_model_size, h, dropout), MultiHeadAttentionNetwork(d_model_size, h, dropout), FeedForwardNetwork(d_model_size, d_ff, dropout), dropout)
        for _ in range(n)
    ])

    transformer = Transformer(Encoder(encoder_layers), Decoder(decoder_layers), src_embed, tgt_embed, src_pos, tgt_pos, ProjectionLayer(d_model_size, target_vocab_size))

    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return transformer


def causal_mask(size: int):
    mask = torch.triu(torch.ones(1, size, size), diagonal=1).type(torch.int)
    return mask == 0


def build_source_tensor(text, tokenizer_src, max_src_len, device):
    sos = tokenizer_src.token_to_id("[SOS]")
    eos = tokenizer_src.token_to_id("[EOS]")
    pad = tokenizer_src.token_to_id("[PAD]")
    token_ids = tokenizer_src.encode(text).ids[:max_src_len - 2]
    num_pads = max_src_len - len(token_ids) - 2
    src = torch.tensor([sos] + token_ids + [eos] + [pad] * num_pads, dtype=torch.long, device=device).unsqueeze(0)
    src_mask = (src != pad).unsqueeze(1).unsqueeze(1).int()
    return src, src_mask


def greedy_decode(model, source, source_mask, tokenizer_tgt, max_len, device):
    sos_idx = tokenizer_tgt.token_to_id("[SOS]")
    eos_idx = tokenizer_tgt.token_to_id("[EOS]")
    encoder_output = model.encode(source, source_mask)
    decoder_input = torch.tensor([[sos_idx]], dtype=source.dtype, device=device)

    while decoder_input.size(1) < max_len:
        decoder_mask = causal_mask(decoder_input.size(1)).to(device)
        out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)
        prob = model.project(out[:, -1])
        _, next_word = torch.max(prob, dim=1)
        decoder_input = torch.cat([decoder_input, next_word.unsqueeze(0)], dim=1)
        if next_word.item() == eos_idx:
            break

    return decoder_input.squeeze(0)


# === Simplified Inference ===

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = get_default_config()

    src_tokenizer = Tokenizer.from_file("tokenizers/meetingbank_transcript.json")
    tgt_tokenizer = Tokenizer.from_file("tokenizers/meetingbank_summary.json")

    model = build_transformer(
        src_vocab_size=src_tokenizer.get_vocab_size(),
        target_vocab_size=tgt_tokenizer.get_vocab_size(),
        src_seq_len=cfg["max_src_len"],
        target_seq_len=cfg["max_tgt_len"],
        d_model_size=cfg["d_model"],
        d_ff=cfg["d_ff"],
        h=cfg["num_heads"],
        dropout=cfg["dropout"],
        n=cfg["num_layers"]
    ).to(device)

    ckpt = torch.load("meeting_model_24.pt", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Read text.txt
    with open("text.txt", "r", encoding="utf-8") as f:
        input_text = f.read().strip()
        print(input_text)

    # Build tensor & generate summary
    source, source_mask = build_source_tensor(input_text, src_tokenizer, cfg["max_src_len"], device)
    out_ids = greedy_decode(model, source, source_mask, tgt_tokenizer, cfg["max_tgt_len"], device)
    summary = tgt_tokenizer.decode(out_ids.detach().cpu().numpy())

    print("\n=== Generated Summary ===\n")
    print(summary)
if __name__ == "__main__":
    main()