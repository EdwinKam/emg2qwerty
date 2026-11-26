# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from omegaconf import OmegaConf

from emg2qwerty.charset import charset
from experiments.tds_conformer.model import TDSConformerCTCModule


def make_model():
    return TDSConformerCTCModule(
        in_features=528, mlp_features=[4], block_channels=[2, 2], kernel_width=3,
        conformer_dim=8, num_heads=2, ffn_dim=16, num_layers=2,
        conformer_kernel=3, dropout=0.0, chunk_frames=4, chunk_batch_size=2,
        optimizer=OmegaConf.create({'_target_': 'torch.optim.Adam', 'lr': 0.001}),
        lr_scheduler=OmegaConf.create({}),
        decoder=OmegaConf.create({'_target_': 'emg2qwerty.decoder.CTCGreedyDecoder'}),
    )


class TDSConformerTest(unittest.TestCase):
    def test_shapes_lengths_padding_and_chunks(self):
        torch.manual_seed(1)
        model = make_model().eval()
        lengths = torch.tensor([18, 11], dtype=torch.int32)
        inputs = torch.randn(18, 2, 2, 16, 33)
        altered = inputs.clone()
        altered[11:, 1] = 100.0
        with torch.no_grad():
            result = model(inputs, lengths)
            changed = model(altered, lengths)
        self.assertEqual(result.shape, (14, 2, charset().num_classes))
        self.assertEqual(model.output_lengths(lengths).tolist(), [14, 7])
        torch.testing.assert_close(result[:7, 1], changed[:7, 1])
        torch.testing.assert_close(result.exp().sum(-1), torch.ones(14, 2))

    def test_chunks_do_not_attend_to_future_chunks(self):
        torch.manual_seed(3)
        model = make_model().eval()
        x = torch.randn(10, 1, 8)
        changed = x.clone()
        changed[4:] += 50
        with torch.no_grad():
            first = model._encode_chunks(x, torch.tensor([10]))
            second = model._encode_chunks(changed, torch.tensor([10]))
        torch.testing.assert_close(first[:4], second[:4])
        self.assertEqual(first.shape, x.shape)

    def test_ctc_training_and_gradient(self):
        torch.manual_seed(2)
        model = make_model()
        model.log = lambda *args, **kwargs: None
        batch = {
            'inputs': torch.randn(18, 2, 2, 16, 33),
            'input_lengths': torch.tensor([18, 12], dtype=torch.int32),
            'targets': torch.tensor([[1, 2], [2, 3], [3, 0]], dtype=torch.int32),
            'target_lengths': torch.tensor([3, 2], dtype=torch.int32),
        }
        loss = model.training_step(batch, 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grad = model.projection.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())

    def test_short_inputs_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, 'must exceed'):
            make_model().output_lengths(torch.tensor([4]))


if __name__ == '__main__':
    unittest.main()
