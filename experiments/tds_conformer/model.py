# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Four-block TDS encoder plus bounded-chunk Conformer CTC."""

import math
from collections import defaultdict
from collections.abc import Sequence

import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torchaudio.models import Conformer
from torchmetrics import MetricCollection

from emg2qwerty.charset import charset
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import MultiBandRotationInvariantMLP, SpectrogramNorm, TDSConvEncoder
from emg2qwerty.tds_bigru import TDSBiGRUCTCModule


class TDSConformerCTCModule(TDSBiGRUCTCModule):
    """Baseline TDS features followed by a small offline Conformer.

    Attention is restricted to disjoint chunks in both training and inference.
    Equal-length chunks are grouped and processed in small microbatches, so a
    full session never creates a session-length-squared attention matrix.
    Sinusoidal positions reset at each chunk. Chunking is part of this model's
    semantics, not an exact approximation to full-session attention.
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        block_channels: Sequence[int],
        kernel_width: int,
        conformer_dim: int,
        num_heads: int,
        ffn_dim: int,
        num_layers: int,
        conformer_kernel: int,
        dropout: float,
        chunk_frames: int,
        chunk_batch_size: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        pl.LightningModule.__init__(self)
        self.save_hyperparameters({
            'in_features': in_features, 'mlp_features': mlp_features,
            'block_channels': block_channels, 'kernel_width': kernel_width,
            'conformer_dim': conformer_dim, 'num_heads': num_heads,
            'ffn_dim': ffn_dim, 'num_layers': num_layers,
            'conformer_kernel': conformer_kernel, 'dropout': dropout,
            'chunk_frames': chunk_frames, 'chunk_batch_size': chunk_batch_size,
            'optimizer': optimizer, 'lr_scheduler': lr_scheduler, 'decoder': decoder,
        })
        if not block_channels or kernel_width < 1:
            raise ValueError('TDS blocks and kernel width must be positive')
        if conformer_dim < 2 or conformer_dim % 2 or num_heads < 1 or conformer_dim % num_heads:
            raise ValueError('conformer_dim must be even and divisible by num_heads')
        if min(num_layers, chunk_frames, chunk_batch_size, ffn_dim) < 1:
            raise ValueError('Conformer layers, dimensions and chunk sizes must be positive')
        if conformer_kernel < 1 or conformer_kernel % 2 != 1:
            raise ValueError('conformer_kernel must be a positive odd number')
        self.time_reduction = len(block_channels) * (kernel_width - 1)
        self.chunk_frames = chunk_frames
        self.chunk_batch_size = chunk_batch_size
        features = self.NUM_BANDS * mlp_features[-1]
        self.normalization = SpectrogramNorm(self.NUM_BANDS * self.ELECTRODE_CHANNELS)
        self.wrist_features = MultiBandRotationInvariantMLP(
            in_features=in_features, mlp_features=mlp_features, num_bands=self.NUM_BANDS
        )
        self.tds = TDSConvEncoder(
            num_features=features, block_channels=block_channels, kernel_width=kernel_width
        )
        self.projection = nn.Linear(features, conformer_dim)
        self.conformer = Conformer(
            input_dim=conformer_dim, num_heads=num_heads, ffn_dim=ffn_dim,
            num_layers=num_layers, depthwise_conv_kernel_size=conformer_kernel,
            dropout=dropout, use_group_norm=True,
        )
        self.classifier = nn.Linear(conformer_dim, charset().num_classes)
        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)
        self.decoder = instantiate(decoder)
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict({
            f'{phase}_metrics': metrics.clone(prefix=f'{phase}/')
            for phase in ('train', 'val', 'test')
        })

    def _position(self, length: int, x: torch.Tensor) -> torch.Tensor:
        """Chunk-local sinusoidal positions; computed in float32 for stability."""
        dims = x.shape[-1]
        positions = torch.arange(length, device=x.device, dtype=torch.float32)[:, None]
        rates = torch.exp(torch.arange(0, dims, 2, device=x.device, dtype=torch.float32)
                          * (-math.log(10000.0) / dims))
        angles = positions * rates
        return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2).to(x.dtype)

    def _encode_chunks(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # x: (time, batch, channels). Group only chunks of exactly equal length,
        # avoiding padding effects in the Conformer's convolution normalization.
        groups = defaultdict(list)
        lengths_list = lengths.detach().cpu().tolist()
        for sample, length in enumerate(lengths_list):
            for start in range(0, length, self.chunk_frames):
                end = min(start + self.chunk_frames, length)
                groups[end - start].append((sample, start, end))
        segments = [[] for _ in lengths_list]
        for length, locations in groups.items():
            for offset in range(0, len(locations), self.chunk_batch_size):
                items = locations[offset:offset + self.chunk_batch_size]
                inputs = torch.stack([x[start:end, sample] for sample, start, end in items])
                inputs = inputs + self._position(length, inputs).unsqueeze(0)
                chunk_lengths = torch.full((len(items),), length, dtype=torch.long, device=x.device)
                encoded, _ = self.conformer(inputs, chunk_lengths)
                for index, (sample, start, _) in enumerate(items):
                    segments[sample].append((start, encoded[index]))
        sequences = [torch.cat([piece for _, piece in sorted(parts)], dim=0) for parts in segments]
        output = pad_sequence(sequences, batch_first=False)
        if output.size(0) < x.size(0):
            output = torch.cat((output, output.new_zeros(
                x.size(0) - output.size(0), output.size(1), output.size(2)
            )), dim=0)
        return output

    def forward(self, inputs: torch.Tensor, input_lengths: torch.Tensor) -> torch.Tensor:
        output_lengths = self.output_lengths(input_lengths)
        x = self.normalization(inputs)
        x = self.wrist_features(x).flatten(start_dim=2)
        x = self.projection(self.tds(x))
        x = self._encode_chunks(x, output_lengths)
        return self.classifier(x).log_softmax(dim=-1)
