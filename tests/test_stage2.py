"""Stage2 rollout adaptation: real-transition sampling, reward labels, paired objective and balancing."""
import copy
import math
import unittest
from unittest.mock import patch

import torch

from tiny_model import SMOOTHING, EpisodeSource, paired_fixture, training_kwargs
from wac.config.adaptation import DEFAULT_LOSS_WEIGHTS
from wac.dataloader.paired import validate_pairs
from wac.dataloader.rewards import smooth_terminal_reward
from wac.dataloader.rollouts import RealTransitions, WorldValuePairedFrames, WorldValueTransitions
from wac.train.forward import paired_losses
from wac.train.losses import (
    ContinuationWindow, PairedLossWindow, RewardWindow, continuation_mask, paired_critic_losses, step_cost_target,
)


def weighted_step(model, batch, **kwargs):
    """Losses of one paired forward and their weighted sum, as the trainer forms it."""
    losses = paired_losses(model, batch, compute_action_loss=False, train_world_q=True, cont_enabled=True, **kwargs)
    return sum(losses[name] * DEFAULT_LOSS_WEIGHTS[name] for name in losses), losses


class RealTransitionTests(unittest.TestCase):
    def test_success_tails_are_starts_failed_tails_are_endpoints_only(self):
        data = RealTransitions(EpisodeSource([18]), EpisodeSource([18], [False]))
        self.assertEqual(data.source_lengths, (18, 17))
        self.assertFalse(bool(data[17]['action_valid_mask'].any()))  # successful final frame: fully padded
        self.assertEqual(float(data[17]['endpoint_cont']), 0.)
        tail = data[34]  # last eligible start of the failed rollout
        self.assertEqual(int(tail['frame_index']), 16)
        self.assertEqual(int(tail['action_valid_mask'].sum()), 1)
        self.assertEqual(int(tail['future_state']), 17)
        self.assertEqual(float(tail['endpoint_cont']), 1.)  # a failed cutoff still bootstraps
        self.assertEqual(float(tail['action_loss_mask']), 0.)
        with self.assertRaises(IndexError):
            data[35]

    def test_eligibility_uses_sealed_outcomes_across_episodes(self):
        data = RealTransitions(EpisodeSource([3, 2, 4]), EpisodeSource([3, 2, 4], [False, True, False]))
        self.assertEqual(data.source_lengths, (9, 7))
        self.assertEqual([(int(data[i]['episode_id']), int(data[i]['frame_index'])) for i in range(9, 16)],
                         [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)])
        self.assertEqual(data.terminal_indices[1].tolist(), [3])
        with self.assertRaises(ValueError):
            RealTransitions(EpisodeSource([3]), EpisodeSource([3]))  # evaluation without sealed outcomes

    def test_gaussian_labels_keep_raw_outcomes_and_do_not_move_the_sampler(self):
        raw = RealTransitions(EpisodeSource([70]), EpisodeSource([70], [False]))
        soft = RealTransitions(EpisodeSource([70]), EpisodeSource([70], [False]), reward_smoothing=SMOOTHING)
        self.assertEqual(raw.source_lengths, soft.source_lengths)
        for i in range(len(raw)):
            a, b = raw[i], soft[i]
            success = i < 70
            self.assertTrue(torch.equal(a['reward_target'], b['reward_raw']))
            self.assertTrue(torch.equal(a['cont'], b['cont']))
            frame = int(b['frame_index'])
            self.assertAlmostEqual(float(b['reward_target']), smooth_terminal_reward(frame, 70, success, **SMOOTHING),
                                   places=7)
            self.assertAlmostEqual(float(b['endpoint_reward']),
                                   smooth_terminal_reward(min(frame + 16, 69), 70, success, **SMOOTHING), places=7)
        raw = RealTransitions(EpisodeSource([70]), EpisodeSource([70], [True]))
        soft = RealTransitions(EpisodeSource([70]), EpisodeSource([70], [True]), reward_smoothing=SMOOTHING)
        for rank in range(8):
            x = WorldValuePairedFrames(raw, rank=rank, world_size=8, terminal_fraction=.02)
            y = WorldValuePairedFrames(soft, rank=rank, world_size=8, terminal_fraction=.02)
            for _ in range(3):
                self.assertTrue(torch.equal(x.sample_indices(16), y.sample_indices(16)))


class PairTests(unittest.TestCase):
    def test_every_start_pairs_with_its_chunk_endpoint(self):
        from torch.utils.data import default_collate
        from data_fixtures import check_pair_observations
        data = RealTransitions(EpisodeSource([1, 8, 80]), EpisodeSource([1, 8, 80], [True, False, True]),
                               reward_smoothing=SMOOTHING)
        for index in range(len(data)):
            anchor, successor = data.pair(index)
            check_pair_observations(anchor, successor)
            validate_pairs(default_collate([anchor, successor]))
            self.assertTrue(anchor['current_loss_mask'])
            self.assertLessEqual(int(successor['frame_index']) - int(anchor['frame_index']), 16)
            rollout = int(anchor['source_id']) == 1
            failed_final = rollout and int(anchor['episode_id']) == 1 and int(successor['frame_index']) == 7
            # A failed final observation is a target only: no current-frame loss, still bootstrapping.
            self.assertEqual(bool(successor['current_loss_mask']), not failed_final)
            if failed_final:
                self.assertEqual((float(successor['cont']), float(successor['reward_target'])), (1., 0.))
            if rollout:
                self.assertEqual((float(anchor['action_loss_mask']), float(successor['action_loss_mask'])), (0., 0.))
        anchor, successor = data.pair(0)  # a one-frame episode pairs with itself
        self.assertEqual(int(anchor['frame_index']), int(successor['frame_index']))
        self.assertFalse(anchor['action_valid_mask'].any())


class SamplerTests(unittest.TestCase):
    def data(self):
        return RealTransitions(EpisodeSource([30, 40]), EpisodeSource([30, 40], [True, False]), reward_smoothing=SMOOTHING)

    def test_paired_frames_balance_sources_keep_terminal_quota_and_resume(self):
        samplers = [WorldValuePairedFrames(self.data(), seed=7, rank=r, world_size=8) for r in range(8)]
        saved = copy.deepcopy(samplers[0].state_dict())
        batches = [s.sample(32) for s in samplers]
        first = batches[0]
        self.assertEqual(first['td_anchor'].tolist(), [True, False] * 16)
        self.assertEqual(int(first['source_id'].sum()), 26)  # 3 expert pairs + 13 rollout pairs
        self.assertTrue(torch.equal(first['frame_index'][1::2], first['pair_endpoint_frame'][::2]))
        anchors = torch.cat([b['cont'].reshape(-1)[::2] for b in batches])
        self.assertGreaterEqual(int((anchors == 0).sum()), 6)  # forced successful-terminal anchors per global 256
        # Failed final observations are successors only, and then carry no current-frame loss.
        for b in batches:
            failed_final = (b['source_id'] == 1) & ~b['episode_success'] & (b['frame_index'] == 39)
            self.assertFalse(bool((failed_final & b['td_anchor']).any()))
            self.assertFalse(bool(b['current_loss_mask'][failed_final].any()))
        samplers[0].load_state_dict(saved)
        again = samplers[0].sample(32)
        for key in first:
            self.assertTrue(torch.equal(first[key], again[key]), key)
        with self.assertRaises(ValueError):
            samplers[0].sample(30)

    def test_world_value_sampler_has_fixed_source_quota_and_resumes(self):
        class Lengths:
            source_lengths = (100000, 100000)
            terminal_indices = (torch.tensor([99999]), torch.tensor([99999]))

        samplers = [WorldValuePairedFrames(Lengths(), rank=r, world_size=8) for r in range(8)]
        for _ in range(4):
            drawn = []
            for s in samplers:
                state = copy.deepcopy(s.state_dict())
                ids = s.sample_indices(16)
                s.load_state_dict(state)
                self.assertTrue(torch.equal(ids, s.sample_indices(16)))
                self.assertEqual(int((ids < 100000).sum()), 3)  # 3 expert + 13 eval pairs per rank
                drawn.append(ids)
            ids = torch.cat(drawn)
            self.assertGreaterEqual(int((ids == 99999).sum()), 1)
            self.assertGreaterEqual(int((ids == 199999).sum()), 5)

    def test_robotwin_stage2_384_quota_and_resume(self):
        from pathlib import Path
        from wac.config.adaptation import load_config

        config = load_config(Path(__file__).resolve().parents[1] / 'configs/stage2/robotwin.json')
        opt = config.optimization
        ranks = len(opt.gpus)
        self.assertEqual((ranks, opt.microbatch, opt.global_batch, opt.accumulation), (8, 48, 384, 1))
        source = WorldValueTransitions(EpisodeSource([80]), EpisodeSource([80], [True]),
                                       reward_smoothing=SMOOTHING)
        samplers = [WorldValuePairedFrames(source, rank=r, world_size=ranks,
                                           terminal_fraction=config.data.terminal_fraction) for r in range(ranks)]
        expert_totals = [0] * ranks
        for _ in range(ranks):
            counts = []
            for rank, sampler in enumerate(samplers):
                saved = sampler.state_dict()
                ids = sampler.sample_indices(opt.microbatch // 2)
                sampler.load_state_dict(saved)
                batch = sampler.sample(opt.microbatch)
                self.assertTrue(torch.equal(batch['frame_index'][::2], ids % 80))
                self.assertEqual(batch['td_anchor'].tolist(), [True, False] * 24)
                sources = batch['source_id']
                self.assertTrue(torch.equal(sources[::2], sources[1::2]))
                expert = int((sources[::2] == 0).sum())
                counts.append(expert)
                expert_totals[rank] += expert
            self.assertEqual(sorted(counts), [4] * 4 + [5] * 4)
        self.assertEqual(expert_totals, [36] * ranks)


class WorldAndCriticTests(unittest.TestCase):
    def test_frame_rewards_keep_their_peak_on_short_and_long_episodes(self):
        for n in (1, 2, 17, 49, 95):
            data = WorldValueTransitions(EpisodeSource([n]), EpisodeSource([n, 20], [True, False]),
                                         reward_smoothing=SMOOTHING)
            for index in range(len(data)):
                for row in data.pair(index):
                    success = index < 2 * n
                    distance = (n if success else 20) - 1 - int(row['frame_index'])
                    target = math.exp(-.5 * (distance / 16) ** 2) if success and distance <= 48 else 0.
                    self.assertAlmostEqual(float(row['reward_target']), target, places=6)
                    self.assertEqual(int(row['steps_to_completion']), distance if success else -1)
                    self.assertEqual(int(row['steps_to_endpoint']), min(distance, 16))
                    self.assertEqual(float(row['action_loss_mask']), 0.)
                    self.assertNotIn('reward_window', row)

    def test_anchor_v_and_world_q_ignore_reward_and_detach_the_endpoint(self):
        from torch.utils.data import default_collate
        data = WorldValueTransitions(EpisodeSource([40]), EpisodeSource([18], [False]),
                                     reward_smoothing=SMOOTHING)
        # Full transition, four-step successful tail, success self-pair and one-step timeout.
        batch = default_collate([row for i in (0, 35, 39, 56) for row in data.pair(i)])
        window = PairedLossWindow([batch], device="cpu")
        values = torch.tensor([0., -.5] * 4, requires_grad=True)
        q = torch.zeros(8, requires_grad=True)
        losses = paired_critic_losses(values, q, batch, window, gamma_step=.997)
        expected = torch.tensor([.5 * .997 ** 16 - 1, .997 ** 4 - 1, 0., .5 * .997 - 1])
        batch["reward_target"].fill_(.7)
        altered = paired_critic_losses(values, q, batch, window, gamma_step=.997)
        for key in ("value_loss", "q_loss"):
            torch.testing.assert_close(losses[key], .5 * expected.square().mean())
            torch.testing.assert_close(losses[key], altered[key])
        sum(losses.values()).backward()
        for grad in (values.grad, q.grad):
            torch.testing.assert_close(grad[::2], -expected / 4)
            self.assertTrue((grad[1::2] == 0).all())

    def test_objective_has_no_actor_term_and_frozen_parameters_do_not_drift(self):
        model, batch = paired_fixture()
        frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
        self.assertTrue(any(n.startswith('policy_expert.action_head') for n in frozen))
        outputs = []

        def hook(module, args, kwargs, prediction):
            for key in ('action', 'image', 'future_state', 'reward', 'cont', 'value', 'world_q'):
                getattr(prediction, key).retain_grad()
            outputs.append(prediction)

        handle = model.register_forward_hook(hook, with_kwargs=True)
        reward_window = RewardWindow(batch['reward_target'], alpha=.5,
                                     sample_mask=batch['current_loss_mask'])
        with patch('wac.train.losses.action_mse_per_root', side_effect=AssertionError('no actor loss')):
            loss, terms = weighted_step(model, batch, gamma_step=.997, reward_window=reward_window,
                                        paired_window=PairedLossWindow([batch], device='cpu'), **training_kwargs())
        handle.remove()
        self.assertEqual(float(terms['action_loss']), 0)
        self.assertGreater(terms['q_loss'].item(), 0)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=.01)
        loss.backward()
        prediction = outputs[-1]
        self.assertIsNone(prediction.action.grad)
        for key in ('image', 'future_state', 'reward', 'cont', 'value', 'world_q'):
            self.assertGreater(float(getattr(prediction, key).grad.abs().max()), 0, key)
        for scores in (prediction.value, prediction.world_q):
            self.assertGreater(scores.grad[0].abs().sum().item(), 0.)
            self.assertEqual(scores.grad[1].abs().sum().item(), 0.)
        self.assertGreater(float(model.txt_in.weight.grad.abs().max()), 0)  # the backbone is adapted
        optimizer.step()
        for name, p in model.named_parameters():
            if name in frozen:
                self.assertTrue(torch.equal(frozen[name], p), name)


class PairedObjectiveTests(unittest.TestCase):
    def step(self, batch, model, *, reward_alpha=.5, cont_alpha=None):
        validate_pairs(batch)
        torch.manual_seed(99)
        reward_window = RewardWindow(batch['reward_target'], alpha=reward_alpha,
                                     sample_mask=batch['current_loss_mask'])
        cont_window = None
        if cont_alpha is not None:
            cont_window = ContinuationWindow(batch['cont'], sample_mask=continuation_mask(batch, 'cpu'),
                                             alpha=cont_alpha)
        return weighted_step(model, batch, gamma_step=.997, reward_window=reward_window,
                             paired_window=PairedLossWindow([batch], device='cpu'), cont_window=cont_window,
                             **training_kwargs())

    def test_step_cost_composes_and_clips_only_bootstrap_values(self):
        successor = torch.tensor([.2, -.4, .997 ** 16 - 1, -2., -.9], requires_grad=True)
        d = torch.tensor([16, 16, 16, 9, 0])
        remaining = torch.tensor([29, 16, 32, -1, 0])
        target = step_cost_target(successor, d, remaining, gamma_step=.997)
        torch.testing.assert_close(target, torch.tensor([.997 ** 16 - 1] * 2 + [.997 ** 32 - 1, -1., 0.]))
        self.assertFalse(target.requires_grad)
        with self.assertRaises(FloatingPointError):
            step_cost_target(successor * float("inf"), d, remaining, gamma_step=.997)

    def test_rollout_actions_train_q_without_imitation(self):
        model, batch = paired_fixture()
        total, terms = self.step(batch, model)
        self.assertEqual(set(terms), {'action_loss', 'image_loss', 'future_state_loss', 'reward_loss', 'cont_loss',
                                      'value_loss', 'q_loss'})
        self.assertTrue(torch.isfinite(total))
        self.assertEqual(float(terms['action_loss']), 0.)  # rollout rows are never imitated
        self.assertGreater(terms['q_loss'].item(), 0.)
        changed = dict(batch, action=batch['action'].clone())
        changed['action'][0].neg_()
        _, other = self.step(changed, model)
        self.assertFalse(torch.equal(terms['q_loss'], other['q_loss']))
        torch.testing.assert_close(terms['value_loss'], other['value_loss'])
        with self.assertRaises(ValueError):
            self.step(dict(batch, reward_target=torch.tensor([[1.5], [.4]])), model)

    def test_reward_and_continuation_balancing_change_only_their_own_term(self):
        model, batch = paired_fixture()
        batch['reward_target'] = torch.tensor([[.2], [0.]])  # one Gaussian-support row, one zero row
        batch['cont'] = torch.tensor([[1.], [0.]])
        batch['steps_to_completion'] = torch.tensor([16, 0])
        batch['steps_to_endpoint'] = torch.tensor([16, 0])
        _, plain = self.step(batch, model, reward_alpha=None)
        _, reward_balanced = self.step(batch, model, reward_alpha=.25)
        _, cont_balanced = self.step(batch, model, reward_alpha=None, cont_alpha=.25)
        for key in plain:
            self.assertEqual(torch.equal(plain[key], reward_balanced[key]), key != 'reward_loss', key)
            self.assertEqual(torch.equal(plain[key], cont_balanced[key]), key != 'cont_loss', key)

    def test_balanced_reward_loss_is_the_alpha_mixture_of_class_means(self):
        target = torch.tensor([0., .001, .03, 0., .05])[:, None]
        prediction = torch.tensor([-2., .001, .02, 1., 3.])[:, None].requires_grad_()
        error = (prediction - target).square()
        for alpha in (.5, .25):
            window = RewardWindow(target, alpha=alpha)
            expected = alpha * error[target > 0].mean() + (1 - alpha) * error[target == 0].mean()
            torch.testing.assert_close(window.loss(prediction, target), expected)
            self.assertAlmostEqual(window.finish()['reward/loss'], float(expected.detach()), places=6)
        torch.testing.assert_close(RewardWindow(target, alpha=None).loss(prediction, target),
                                   error.mean())
