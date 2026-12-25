'''Text -> motion: the tokenizer, the two transformers and the text encoder put together.'''
import json
import os

import numpy as np
import torch
from safetensors.torch import load_file

from .motion import DIM, MAX_FRAMES, smooth, splice
from .text_encoder import TextEncoder
from .token_models import MaskTransformer, ResidualTransformer
from .vq import MotionVQ


class Generator:
    '''weights: a folder with config.json and the .safetensors files (see assets.py)'''

    def __init__(self, weights, device='cpu'):
        with open(os.path.join(weights, 'config.json'), encoding='utf-8') as f:
            c = json.load(f)
        self.device = torch.device(device)
        self.version = c['version']
        self.num_tokens, self.num_quantizers = c['vq']['num_tokens'], c['vq']['num_quantizers']
        self.unit = 2 ** c['vq']['down_t']  # frames per token
        shared = dict(num_tokens=self.num_tokens, code_dim=c['vq']['code_dim'], text_dim=c['text_dim'])

        def load(model, name):
            sd = load_file(os.path.join(weights, name))
            extra = {k: sd.pop(k) for k in ('mean', 'std') if k in sd}
            model.load_state_dict(sd)
            return model.to(self.device).eval().requires_grad_(False), extra

        self.vq, stats = load(MotionVQ(dim=DIM, **c['vq']), 'vq.safetensors')
        self.mean, self.std = stats['mean'].numpy(), stats['std'].numpy()
        self.mask, _ = load(MaskTransformer(**shared, **c['mask_transformer']), 'mask_transformer.safetensors')
        self.residual, _ = load(ResidualTransformer(num_quantizers=self.num_quantizers, **shared,
                                                    **c['residual_transformer']), 'residual_transformer.safetensors')
        self.text_encoder = TextEncoder(c['text_encoder']).to(self.device)

    @torch.no_grad()
    def generate(self, text, n, n_frames, seed, cond_scale, res_cond_scale, time_steps, temperature, topk):
        '''n motions for one text -> motions (n, n_frames, 272), token ids (n, n_frames // 4, 6)'''
        torch.manual_seed(seed)
        lengths = torch.full((n,), n_frames // self.unit, dtype=torch.long, device=self.device)
        cond = self.text_encoder([text] * n)
        ids = self.mask.generate(cond, lengths, timesteps=time_steps, cond_scale=cond_scale, temperature=temperature,
                                 topk_thres=topk)
        ids = self.residual.generate(ids, cond, lengths, cond_scale=res_cond_scale)
        return self.decode(ids)[:, :n_frames], ids.cpu().numpy()

    @torch.no_grad()
    def generate_spliced(self, lower, upper, n, n_frames, seed, *params):
        '''the legs and the path follow the text `lower`, the upper body follows `upper`'''
        lo, _ = self.generate(lower, n, n_frames, seed, *params)
        up, _ = self.generate(upper, n, n_frames, seed + 1, *params)
        x = (np.stack([splice(a, b) for a, b in zip(lo, up)]) - self.mean) / self.std
        ids = self.vq.encode(torch.as_tensor(x, dtype=torch.float32, device=self.device))
        return self.decode(ids)[:, :n_frames], ids.cpu().numpy()

    @torch.no_grad()
    def decode(self, ids):
        '''token ids (B, N, 6) -> motions (B, 4 N, 272)'''
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        return smooth(self.vq.decode(ids).cpu().numpy() * self.std + self.mean)

    @torch.no_grad()
    def join(self, ids, bounds, texts, seeds, k, gap, ctx, cond_scale, res_cond_scale, time_steps, temperature, topk):
        '''Make the transitions between clips natural: around every boundary, regenerate k tokens on each side and
        `gap` inserted tokens, seeing `ctx` tokens of context on each side.
        ids (N, 6): the clips' tokens one after another; bounds: where clip i + 1 starts; texts, seeds: one per boundary
        (an empty text: no text condition). -> new ids, new boundaries, regenerated ranges [a, b)'''
        ids = np.asarray(ids, dtype=np.int64)
        new_bounds, spans, shift = [], [], 0
        for b, text, seed in zip(bounds, texts, seeds):
            torch.manual_seed(seed)
            b += shift
            if gap:
                ids = np.concatenate([ids[:b], np.zeros((gap, ids.shape[1]), ids.dtype), ids[b:]])
                shift += gap
            a0, a1 = max(0, b - k), min(len(ids), b + gap + k)  # regenerated range
            c = max(0, min(ctx, (MAX_FRAMES // self.unit - (a1 - a0)) // 2))
            w0, w1 = max(0, a0 - c), min(len(ids), a1 + c)  # what the transformers see
            base = torch.as_tensor(ids[None, w0:w1, 0], device=self.device)
            mask = torch.zeros_like(base, dtype=torch.bool)
            mask[:, a0 - w0:a1 - w0] = True
            lengths = torch.tensor([w1 - w0], device=self.device)
            cond = self.text_encoder([text])
            new = self.mask.edit(cond, base, lengths, mask, no_text=not text, timesteps=time_steps,
                                 cond_scale=cond_scale, temperature=temperature, topk_thres=topk)
            new = self.residual.generate(new, cond, lengths, cond_scale=res_cond_scale if text else 0)
            ids[a0:a1] = new[0, a0 - w0:a1 - w0].cpu().numpy()
            new_bounds.append(b + gap // 2)
            spans.append((a0, a1))
        return ids, new_bounds, spans
