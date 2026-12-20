from copy import deepcopy
import math
import unittest

import torch

from jepa import VideoJEPA, encode_clips, jepa_loss, probe_r2
from pendulum import make_examples, make_videos, render, simulate


class PendulumTests(unittest.TestCase):
    def test_damping_loses_energy_and_preserves_rest_state(self):
        initial = torch.tensor([[1.0, 0.5], [0.0, 0.0]], dtype=torch.double)
        states = simulate(initial, 32)
        angle, velocity = states[0].unbind(dim=-1)
        energy = 0.5 * velocity.square() + 9.81 * (1 - angle.cos())
        self.assertTrue(torch.all(energy[1:] < energy[:-1]))
        torch.testing.assert_close(states[1], torch.zeros_like(states[1]))

    def test_render_periodicity_and_video_reproducibility(self):
        angles = torch.tensor([0.0, 2 * math.pi, math.pi / 2], dtype=torch.double)
        frames = render(angles)
        torch.testing.assert_close(frames[0], frames[1])
        self.assertFalse(torch.allclose(frames[0], frames[2]))
        videos, states = make_videos(3, 8, seed=7)
        again, again_states = make_videos(3, 8, seed=7)
        self.assertEqual(videos.shape, (3, 8, 32, 32))
        torch.testing.assert_close(videos, again)
        torch.testing.assert_close(states, again_states)

    def test_windows_and_labels_are_aligned_within_trajectories(self):
        videos = torch.arange(16).reshape(2, 8, 1, 1)
        states = torch.zeros(2, 8, 2)
        states[..., 0] = torch.arange(8) / 4
        states[..., 1] = videos[..., 0, 0]
        context, future, labels = make_examples(videos, states, clip_frames=2, gap=1)
        for row in range(8):
            video, start = divmod(row, 4)
            torch.testing.assert_close(context[row], videos[video, start:start + 2])
            torch.testing.assert_close(future[row], videos[video, start + 3:start + 5])
            angle, velocity = states[video, start + 1]
            torch.testing.assert_close(labels[row], torch.stack((angle.sin(), angle.cos(), velocity)))


class JEPATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_optimizer_updates_online_and_predictor_but_only_ema_updates_target(self):
        model = VideoJEPA(latent_dim=6)
        old_context = deepcopy(model.context_encoder)
        old_predictor = deepcopy(model.predictor)
        for online, target in zip(old_context.parameters(), model.target_encoder.parameters()):
            torch.testing.assert_close(online, target)

        context, future, _ = make_examples(*make_videos(4, 9, seed=21))
        optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=0.1)
        latent, prediction, target = model(context, future)
        self.assertEqual(latent.shape, (8, 6))
        self.assertEqual(target.shape, prediction.shape)
        self.assertFalse(target.requires_grad)
        loss, _ = jepa_loss(latent, prediction, target)
        loss.backward()
        optimizer.step()
        for before, after in [(old_context, model.context_encoder), (old_predictor, model.predictor)]:
            self.assertTrue(any(not torch.equal(p, q) for p, q in zip(before.parameters(), after.parameters())))
        for before, frozen in zip(old_context.parameters(), model.target_encoder.parameters()):
            self.assertIsNone(frozen.grad)
            torch.testing.assert_close(frozen, before)

        model.update_target(momentum=0.75)
        for before, online, target_param in zip(
            old_context.parameters(), model.context_encoder.parameters(), model.target_encoder.parameters()
        ):
            torch.testing.assert_close(target_param, before.lerp(online, 0.25))

    def test_variance_floor_penalizes_constant_latents(self):
        collapsed = torch.zeros(4, 3)
        spread = torch.tensor([-1., 1., -1., 1.]).unsqueeze(1).expand_as(collapsed)
        collapsed_loss, collapsed_mse = jepa_loss(collapsed, collapsed, collapsed)
        spread_loss, spread_mse = jepa_loss(spread, collapsed, collapsed)
        self.assertEqual(collapsed_mse, spread_mse)
        self.assertGreater(collapsed_loss, spread_loss)

    def test_probe_scores_held_out_data_and_encoding_stops_gradients(self):
        generator = torch.Generator().manual_seed(19)
        features = torch.randn(40, 4, generator=generator, dtype=torch.double)
        weights = torch.randn(4, 3, generator=generator, dtype=torch.double)
        labels = features @ weights + torch.tensor([2., 1., -3.])
        r2 = probe_r2(features[:30], labels[:30], features[30:], labels[30:])
        self.assertTrue(torch.all(r2 > 0.999))
        incorrect_r2 = probe_r2(features[:30], labels[:30], features[30:], -labels[30:])
        self.assertTrue(torch.all(incorrect_r2 < 0))
        encoder = torch.nn.Linear(4, 3, dtype=torch.double)
        embeddings = encode_clips(encoder, features, batch_size=7)
        self.assertFalse(embeddings.requires_grad)
        torch.testing.assert_close(embeddings, encoder(features))
