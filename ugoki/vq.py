'''
Motion tokenizer: a residual VQ-VAE (inference only).

A motion (T frames, 272 features) is encoded into T / 4 steps of 6 token ids each, and decoded back.
Adapted from MoMask (https://github.com/EricGuo5513/momask-codes, MIT License).
'''
import torch
from torch import nn
from torch.nn import functional as F


class ResBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.conv1 = nn.Conv1d(width, width, 3, 1, dilation, dilation)
        self.conv2 = nn.Conv1d(width, width, 1)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(F.relu(x))))


class Resnet1D(nn.Module):
    def __init__(self, width, depth, growth):
        super().__init__()
        self.model = nn.Sequential(*[ResBlock(width, growth ** d) for d in reversed(range(depth))])

    def forward(self, x):
        return self.model(x)


class Encoder(nn.Module):
    def __init__(self, dim, code_dim, down_t, stride_t, width, depth, growth):
        super().__init__()
        blocks = [nn.Conv1d(dim, width, 3, 1, 1), nn.ReLU()]
        for _ in range(down_t):
            blocks.append(nn.Sequential(nn.Conv1d(width, width, stride_t * 2, stride_t, stride_t // 2),
                                        Resnet1D(width, depth, growth)))
        blocks.append(nn.Conv1d(width, code_dim, 3, 1, 1))
        self.model = nn.Sequential(*blocks)

    def forward(self, x):
        return self.model(x)


class Decoder(nn.Module):
    def __init__(self, dim, code_dim, down_t, width, depth, growth):
        super().__init__()
        blocks = [nn.Conv1d(code_dim, width, 3, 1, 1), nn.ReLU()]
        for _ in range(down_t):
            blocks.append(nn.Sequential(Resnet1D(width, depth, growth), nn.Upsample(scale_factor=2, mode='nearest'),
                                        nn.Conv1d(width, width, 3, 1, 1)))
        blocks += [nn.Conv1d(width, width, 3, 1, 1), nn.ReLU(), nn.Conv1d(width, dim, 3, 1, 1)]
        self.model = nn.Sequential(*blocks)

    def forward(self, x):
        return self.model(x)


class Codebook(nn.Module):
    def __init__(self, num_tokens, code_dim):
        super().__init__()
        self.register_buffer('codebook', torch.zeros(num_tokens, code_dim))

    def nearest(self, x):
        '''(n, code_dim) -> ids of the nearest codes (n,)'''
        c = self.codebook
        return (2 * x @ c.t() - (x ** 2).sum(-1, keepdim=True) - (c ** 2).sum(-1)).argmax(-1)


class ResidualVQ(nn.Module):
    def __init__(self, num_quantizers, num_tokens, code_dim):
        super().__init__()
        self.layers = nn.ModuleList([Codebook(num_tokens, code_dim) for _ in range(num_quantizers)])


class MotionVQ(nn.Module):
    def __init__(self, dim, num_tokens, num_quantizers, code_dim, down_t, stride_t, width, depth, growth):
        super().__init__()
        self.encoder = Encoder(dim, code_dim, down_t, stride_t, width, depth, growth)
        self.decoder = Decoder(dim, code_dim, down_t, width, depth, growth)
        self.quantizer = ResidualVQ(num_quantizers, num_tokens, code_dim)

    def encode(self, x):
        '''normalized motions (B, T, dim) -> token ids (B, T / 4, Q)'''
        h = self.encoder(x.permute(0, 2, 1).float()).permute(0, 2, 1)
        B, N, C = h.shape
        residual, ids = h.reshape(-1, C), []
        for layer in self.quantizer.layers:
            i = layer.nearest(residual)
            residual = residual - layer.codebook[i]
            ids.append(i.view(B, N))
        return torch.stack(ids, -1)

    def decode(self, ids):
        '''token ids (B, N, Q) (-1: nothing) -> normalized motions (B, 4 N, dim)'''
        h = 0.
        for q, layer in enumerate(self.quantizer.layers[:ids.shape[-1]]):
            i = ids[..., q]
            h = h + layer.codebook[i.clamp(min=0)].masked_fill((i < 0).unsqueeze(-1), 0.)
        return self.decoder(h.permute(0, 2, 1)).permute(0, 2, 1)
