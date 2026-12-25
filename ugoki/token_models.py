'''
The two transformers that turn a text into motion tokens (inference only).

  MaskTransformer      fills the first token layer by iterative masked decoding (generate), or refills a masked
                       range of an existing sequence (edit)
  ResidualTransformer  predicts the remaining token layers one after another

Both take the text as a prefix of token features (see text_encoder.py) and use classifier-free guidance.
Adapted from MoMask (https://github.com/EricGuo5513/momask-codes, MIT License).
'''
import math

import torch
from torch import nn
from torch.distributions.categorical import Categorical
from torch.nn import functional as F


def lengths_to_mask(lengths, max_len):
    return torch.arange(max_len, device=lengths.device).expand(len(lengths), max_len) < lengths.unsqueeze(1)


def top_k(logits, thres):
    '''keep the top (1 - thres) share of the logits, the rest is -inf'''
    val, ind = logits.topk(math.ceil((1 - thres) * logits.shape[-1]), dim=-1)
    return torch.full_like(logits, float('-inf')).scatter_(-1, ind, val)


def gumbel_sample(logits, temperature):
    log = lambda t: torch.log(t.clamp(min=1e-20))  # noqa: E731
    # drawn token by token (B, K, N), so that a seed gives the same motion as in the online demo
    B, N, K = logits.shape
    noise = torch.zeros(B, K, N, device=logits.device).uniform_(0, 1).transpose(1, 2)
    return (logits / max(temperature, 1e-10) - log(-log(noise))).argmax(-1)


def null_text(text):
    '''the "no text" condition: a single token of zero features'''
    feat, pad = text
    pad = torch.ones_like(pad)
    pad[:, 0] = False
    return torch.zeros_like(feat), pad


class InputProcess(nn.Module):
    def __init__(self, code_dim, latent_dim):
        super().__init__()
        self.poseEmbedding = nn.Linear(code_dim, latent_dim)

    def forward(self, x):
        return self.poseEmbedding(x.permute(1, 0, 2))  # (N, B, latent_dim)


class PositionalEncoding(nn.Module):
    def __init__(self, dim, max_len=5000):
        super().__init__()
        t = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        w = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(t * w), torch.cos(t * w)
        self.register_buffer('pe', pe.unsqueeze(1))

    def forward(self, x):
        return x + self.pe[:x.shape[0]]


class OutputProcess(nn.Module):
    def __init__(self, out_dim, latent_dim):
        super().__init__()
        self.dense = nn.Linear(latent_dim, latent_dim)
        self.LayerNorm = nn.LayerNorm(latent_dim, eps=1e-12)
        self.poseFinal = nn.Linear(latent_dim, out_dim)

    def forward(self, x):
        return self.poseFinal(self.LayerNorm(F.gelu(self.dense(x)))).permute(1, 0, 2)  # (B, N, out_dim)


class TextToTokens(nn.Module):
    '''what the two transformers share'''

    def __init__(self, out_dim, code_dim, text_dim, latent_dim, ff_size, n_layers, n_heads):
        super().__init__()
        self.input_process = InputProcess(code_dim, latent_dim)
        self.position_enc = PositionalEncoding(latent_dim)
        layer = nn.TransformerEncoderLayer(latent_dim, n_heads, ff_size, activation='gelu')
        self.seqTransEncoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.cond_emb = nn.Linear(text_dim, latent_dim)
        self.cond_type_emb = nn.Parameter(torch.zeros(1, 1, latent_dim))
        self.output_process = OutputProcess(out_dim, latent_dim)

    def run(self, x, padding, text, extra=None):
        '''x (B, N, code_dim), padding (B, N), extra: more prefix tokens (K, B, latent_dim) -> (B, N, out_dim)'''
        feat, text_padding = text
        prefix = [(self.cond_emb(feat) + self.cond_type_emb).permute(1, 0, 2)]
        pads = [text_padding]
        if extra is not None:
            prefix.append(extra)
            pads.append(torch.zeros_like(padding[:, :len(extra)]))
        n = sum(len(p) for p in prefix)
        seq = torch.cat([*prefix, self.position_enc(self.input_process(x))])
        return self.output_process(self.seqTransEncoder(seq, src_key_padding_mask=torch.cat([*pads, padding], 1))[n:])


class MaskTransformer(TextToTokens):
    def __init__(self, num_tokens, code_dim, **kw):
        super().__init__(num_tokens, code_dim, **kw)
        self.mask_id, self.pad_id = num_tokens, num_tokens + 1
        self.token_emb = nn.Embedding(num_tokens + 2, code_dim)

    def logits(self, ids, padding, text, cond_scale, no_text):
        if no_text:
            return self.run(self.token_emb(ids), padding, null_text(text))
        cond = self.run(self.token_emb(ids), padding, text)
        if cond_scale == 1:
            return cond
        uncond = self.run(self.token_emb(ids), padding, null_text(text))
        return uncond + (cond - uncond) * cond_scale

    def generate(self, text, lengths, **kw):
        '''-> token ids (B, N) of the first layer'''
        padding = ~lengths_to_mask(lengths, int(lengths.max()))
        ids = torch.where(padding, self.pad_id, self.mask_id)
        return self._decode(text, ids, ~padding, padding, **kw)

    def edit(self, text, ids, lengths, edit_mask, no_text=False, **kw):
        '''regenerate the tokens where edit_mask is True, keep the others'''
        padding = ~lengths_to_mask(lengths, ids.shape[1])
        edit_mask = edit_mask & ~padding
        return self._decode(text, torch.where(edit_mask, self.mask_id, ids), edit_mask, padding, no_text=no_text, **kw)

    @torch.no_grad()
    def _decode(self, text, ids, free, padding, timesteps, cond_scale, temperature, topk_thres, no_text=False):
        n_free = free.sum(-1)
        scores = torch.where(free, 0., 1e5)
        for t in torch.linspace(0, 1, timesteps, device=ids.device):
            # mask the tokens with the lowest scores again (cosine schedule), then fill them all
            n_mask = torch.round(torch.cos(t * math.pi * 0.5) * n_free).clamp(min=1)
            masked = scores.argsort(dim=1).argsort(dim=1) < n_mask.unsqueeze(-1)
            ids = torch.where(masked, self.mask_id, ids)
            logits = self.logits(ids, padding, text, cond_scale, no_text)
            pred = Categorical(F.softmax(top_k(logits, topk_thres) / temperature, dim=-1)).sample()
            ids = torch.where(masked, pred, ids)
            scores = logits.softmax(-1).gather(2, pred.unsqueeze(-1)).squeeze(-1).masked_fill(~masked, 1e5)
        return torch.where(padding, -1, ids)


class ResidualTransformer(TextToTokens):
    def __init__(self, num_tokens, num_quantizers, code_dim, latent_dim, **kw):
        super().__init__(code_dim, code_dim, latent_dim=latent_dim, **kw)
        self.pad_id, self.num_quantizers = num_tokens, num_quantizers
        self.quant_emb = nn.Linear(num_quantizers, latent_dim)
        # the output weights of layer q are the input embeddings of layer q + 1
        self.embed_proj_shared_weight = nn.Parameter(torch.zeros(num_quantizers - 2, num_tokens + 1, code_dim))
        self.token_embed_weight_ = nn.Parameter(torch.zeros(1, num_tokens + 1, code_dim))
        self.output_proj_weight_ = nn.Parameter(torch.zeros(1, num_tokens + 1, code_dim))

    @torch.no_grad()
    def generate(self, ids, text, lengths, cond_scale, temperature=1, topk_thres=0.9):
        '''first-layer ids (B, N) -> ids of all layers (B, N, Q)'''
        emb_in = torch.cat([self.token_embed_weight_, self.embed_proj_shared_weight])
        emb_out = torch.cat([self.embed_proj_shared_weight, self.output_proj_weight_])
        padding = ~lengths_to_mask(lengths, ids.shape[1])
        ids = torch.where(padding, self.pad_id, ids)
        layers, history = [ids], 0.
        for q in range(1, self.num_quantizers):
            history = history + emb_in[q - 1][ids]
            onehot = F.one_hot(torch.full((len(ids),), q, device=ids.device), self.num_quantizers).float()
            layer_token = self.quant_emb(onehot).unsqueeze(0)

            def logits(cond):
                return self.run(history, padding, cond, layer_token) @ emb_out[q - 1].t()

            out = logits(text)
            if cond_scale != 1:
                uncond = logits(null_text(text))
                out = uncond + (out - uncond) * cond_scale
            ids = torch.where(padding, self.pad_id, gumbel_sample(top_k(out, topk_thres), temperature))
            layers.append(ids)
        out = torch.stack(layers, -1)
        return torch.where(out == self.pad_id, -1, out)
