# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""A residual 1D convolutional network over the raw 12-lead signal.

The architecture is deliberately ordinary. The question this step asks is not
whether a cleverer network can be built, it is whether a network that reads the
raw waveform beats 103 numbers that a cardiologist would recognise. A novel
architecture would confound that question.

Shape of the argument:
  - the stem is a wide kernel, 150 ms at 100 Hz, so the first layer can see a
    whole QRS complex rather than a fragment of one
  - convolution is shared across all 12 leads at the input, so the first layer
    learns a spatial combination of leads, which is what lead derivation and
    QRS axis are doing by hand in step 2
  - pooling halves time four times, from 1000 samples to about 31, so the head
    sees roughly one feature vector per 300 ms of recording
  - the head pools over time by both mean and max. Mean is the right summary
    for a persistent abnormality such as a healed infarction, max for a
    transient one. Both are given to the classifier rather than choosing.
"""

import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel=9, dropout=0.2, pool=2):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.skip = (nn.Identity() if c_in == c_out
                     else nn.Conv1d(c_in, c_out, 1, bias=False))
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool1d(pool) if pool > 1 else nn.Identity()

    def forward(self, x):
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(self.drop(h)))
        return self.pool(self.act(h + self.skip(x)))


class ECGCNN(nn.Module):
    def __init__(self, n_leads=12, widths=(64, 128, 128, 256),
                 stem_kernel=15, dropout=0.2, head_dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, widths[0], stem_kernel, stride=2,
                      padding=stem_kernel // 2, bias=False),
            nn.BatchNorm1d(widths[0]),
            nn.ReLU(inplace=True),
        )
        blocks, c = [], widths[0]
        for w in widths:
            blocks.append(ResBlock(c, w, dropout=dropout))
            c = w
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Linear(2 * c, 256), nn.ReLU(inplace=True),
            nn.Dropout(head_dropout), nn.Linear(256, 1),
        )

    def forward(self, x):
        h = self.blocks(self.stem(x))
        pooled = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return self.head(pooled)
