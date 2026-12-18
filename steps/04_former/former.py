# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Three transformers over an ECG, differing only in what a token is.

A transformer has to be told what the units of the sequence are. For an ECG
there are three defensible answers and they are not equivalent, so all three are
built and trained identically. The architecture hyperparameters are chosen to
land all three near the step 3 CNN's 1.66M parameters, because otherwise the
experiment measures the budget rather than the idea.

  PatchFormer   a token is a fixed 250 ms slice of all 12 leads. This is the
                vision-transformer move applied to a signal: cut the input into
                equal pieces and let attention do the rest. It assumes nothing
                about cardiac structure, which is the appeal and the risk.

  HybridFormer  a token is a convolutional feature vector. A short conv stem
                runs first, then attention runs over what it produces. The
                convolution supplies translation equivariance, which a raw
                patch embedding has to learn from data, and attention supplies
                the long range mixing.

  BeatFormer    a token is ONE HEARTBEAT, located by the same R-peak detector
                used in step 2. This is the only one of the three whose
                tokenisation is a claim about the domain: that the natural unit
                of an ECG is the beat, not an arbitrary 250 ms window, and that
                what matters is how beats differ from one another. It is also
                the only one that can attend from one beat to another directly
                rather than through a fixed grid.

BeatFormer uses zero padding for records with fewer beats than the budget and
recovers the padding mask inside forward() from the tokens themselves, so no
separate mask tensor has to be carried through the shared training code.
"""

import torch
import torch.nn as nn


def _encoder(d_model, depth, heads, ff_mult=4, dropout=0.1):
    layer = nn.TransformerEncoderLayer(
        d_model=d_model, nhead=heads, dim_feedforward=ff_mult * d_model,
        dropout=dropout, activation="gelu", batch_first=True,
        norm_first=True)
    return nn.TransformerEncoder(layer, num_layers=depth,
                                 enable_nested_tensor=False)


class _Head(nn.Module):
    """CLS token plus mean over real tokens, concatenated, then a linear map.

    Taking both is the same decision as in step 3: a persistent abnormality is
    summarised by the mean, a localised one by a token the CLS can single out.
    """

    def __init__(self, d_model, dropout=0.3):
        super().__init__()
        self.norm = nn.LayerNorm(2 * d_model)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * d_model, 1)

    def forward(self, h, mask=None):
        cls = h[:, 0]
        rest = h[:, 1:]
        if mask is None:
            pooled = rest.mean(dim=1)
        else:
            w = (~mask[:, 1:]).float().unsqueeze(-1)
            pooled = (rest * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        return self.fc(self.drop(self.norm(torch.cat([cls, pooled], dim=1))))


class PatchFormer(nn.Module):
    def __init__(self, n_leads=12, n_samples=1000, patch=25, d_model=176,
                 depth=4, heads=8, dropout=0.1):
        super().__init__()
        self.patch = patch
        n_tokens = n_samples // patch
        self.embed = nn.Linear(n_leads * patch, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, n_tokens + 1, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.enc = _encoder(d_model, depth, heads, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.head = _Head(d_model)

    def forward(self, x):                       # x: (B, 12, 1000)
        b, c, t = x.shape
        tok = x.reshape(b, c, t // self.patch, self.patch)
        tok = tok.permute(0, 2, 1, 3).reshape(b, t // self.patch, -1)
        h = self.embed(tok)
        h = torch.cat([self.cls.expand(b, -1, -1), h], dim=1) + self.pos
        return self.head(self.norm(self.enc(h)))


class HybridFormer(nn.Module):
    def __init__(self, n_leads=12, d_model=176, depth=3, heads=8,
                 widths=(64, 128, 128), dropout=0.1):
        super().__init__()
        from cnn1d import ResBlock          # same block as step 3, on purpose

        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, widths[0], 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(widths[0]), nn.ReLU(inplace=True))
        blocks, c = [], widths[0]
        for w in widths[1:]:
            blocks.append(ResBlock(c, w, dropout=0.2))
            c = w
        self.blocks = nn.Sequential(*blocks)
        self.proj = nn.Linear(c, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, 1 + 512, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.enc = _encoder(d_model, depth, heads, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.head = _Head(d_model)

    def forward(self, x):
        h = self.blocks(self.stem(x))           # (B, C, L)
        h = self.proj(h.transpose(1, 2))        # (B, L, d)
        b, n, _ = h.shape
        h = torch.cat([self.cls.expand(b, -1, -1), h], dim=1)
        h = h + self.pos[:, :n + 1]
        return self.head(self.norm(self.enc(h)))


class BeatEncoder(nn.Module):
    """One beat, 12 leads by beat_len samples, to one token."""

    def __init__(self, n_leads=12, d_model=176, widths=(64, 128)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_leads, widths[0], 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(widths[0]), nn.ReLU(inplace=True),
            nn.Conv1d(widths[0], widths[1], 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(widths[1]), nn.ReLU(inplace=True))
        self.proj = nn.Linear(2 * widths[1], d_model)

    def forward(self, x):                       # (B*K, 12, beat_len)
        h = self.net(x)
        return self.proj(torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1))


class BeatFormer(nn.Module):
    def __init__(self, n_leads=12, beat_len=66, max_beats=16, d_model=176,
                 depth=4, heads=8, dropout=0.1):
        super().__init__()
        self.beat_len, self.max_beats = beat_len, max_beats
        self.beat = BeatEncoder(n_leads, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, max_beats + 1, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.enc = _encoder(d_model, depth, heads, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.head = _Head(d_model)

    def forward(self, x):                       # (B, 12, max_beats*beat_len)
        b, c, _ = x.shape
        beats = x.reshape(b, c, self.max_beats, self.beat_len)
        beats = beats.permute(0, 2, 1, 3)       # (B, K, 12, L)
        # a padded beat is exactly zero everywhere, which no real beat is
        pad = beats.abs().amax(dim=(2, 3)) == 0
        flat = beats.reshape(b * self.max_beats, c, self.beat_len)
        tok = self.beat(flat).reshape(b, self.max_beats, -1)
        h = torch.cat([self.cls.expand(b, -1, -1), tok], dim=1) + self.pos
        mask = torch.cat([torch.zeros(b, 1, dtype=torch.bool,
                                      device=x.device), pad], dim=1)
        # a record whose beats all failed would be fully masked, which the
        # attention cannot normalise; keep its first token alive
        mask[mask.all(dim=1), 0] = False
        h = self.enc(h, src_key_padding_mask=mask)
        return self.head(self.norm(h), mask=mask)


MODELS = {"PatchFormer": PatchFormer, "HybridFormer": HybridFormer,
          "BeatFormer": BeatFormer}
