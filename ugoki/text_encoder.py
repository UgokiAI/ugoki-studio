'''Japanese text encoder (sbintuitions/modernbert-ja-310m, MIT License): one feature vector per text token.'''
import torch
from torch import nn


class TextEncoder(nn.Module):
    def __init__(self, path, max_length=128):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(path, padding_side='right')
        # reference_compile=False: do not torch.compile parts of the model (needs a C++ compiler on some systems)
        self.model = AutoModel.from_pretrained(path, torch_dtype=torch.bfloat16, reference_compile=False).eval()

    @torch.no_grad()
    def forward(self, texts):
        '''list of str -> features (B, L, 768) float, padding mask (B, L), True = padding'''
        device = next(self.model.parameters()).device
        batch = self.tokenizer(list(texts), padding=True, truncation=True, max_length=self.max_length,
                               return_tensors='pt').to(device)
        return self.model(**batch).last_hidden_state.float(), batch['attention_mask'] == 0
