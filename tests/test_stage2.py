"""Stage2 rollout adaptation: real-transition sampling, reward labels, paired objective and balancing."""
import copy
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from tiny_model import DISCOUNTED_REWARD, SMOOTHING, EpisodeSource, paired_fixture, training_kwargs
from wac.config.adaptation import DEFAULT_LOSS_WEIGHTS
from wac.dataloader.rollouts import BalancedFrames, PairedFrames, RealTransitions, TaskBalancedFrames
from wac.train.objectives.td import td_target
from wac.train.adaptation.step import paired_losses
from wac.train.adaptation.trainer import AdaptationTrainer
from wac.train.objectives.losses import ContinuationWindow, RewardWindow, continuation_mask
from wac.train.objectives.paired_td import PairedLossWindow
from wac.dataloader.rewards import smooth_terminal_reward
from wac.train.adaptation.world_value import (WorldValuePairedFrames, WorldValueTransitions,
                                           configure_world_value_only, discounted_reward, value_target)



def weighted_step(model, batch, *, weights=None, **kwargs):
    """Losses of one paired forward and their weighted sum, as the trainer forms it."""
    weights = dict(DEFAULT_LOSS_WEIGHTS, q_loss=0.) if weights is None else weights
    losses = paired_losses(model, batch, compute_action_loss=weights['action_loss'] > 0, **kwargs)
    return sum(losses[name] * weights[name] for name in losses), losses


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
            x = BalancedFrames(raw, rank=rank, world_size=8, terminal_fraction=.02)
            y = BalancedFrames(soft, rank=rank, world_size=8, terminal_fraction=.02)
            for _ in range(3):
                self.assertTrue(torch.equal(x.sample_indices(32), y.sample_indices(32)))


class PairTests(unittest.TestCase):
    def test_every_start_pairs_with_its_chunk_endpoint(self):
        from torch.utils.data import default_collate
        from wac.dataloader.paired import check_pair_observations, validate_pairs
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
    def test_task_roots_have_equal_source_task_quotas_on_every_rank(self):
        import bisect
        import collections
        tasks = list('abcdefgh')
        lengths = [3 + 11 * i + j for i in range(8) for j in range(3)]
        names = [t for t in tasks for _ in range(3)]
        data = RealTransitions(EpisodeSource(lengths, tasks=names),
                               EpisodeSource(lengths, [i % 2 == 0 for i in range(24)], tasks=names))
        for rank in range(8):
            sampler = TaskBalancedFrames(data, tasks=tasks, rank=rank, world_size=8)
            for _ in range(5):
                state = sampler.state_dict()
                ids = sampler.sample_indices(64)
                sampler.load_state_dict(state)
                self.assertTrue(torch.equal(ids, sampler.sample_indices(64)))
                counts = collections.Counter()
                for index in ids.tolist():
                    source = int(index >= data.source_lengths[0])
                    local = index - source * data.source_lengths[0]
                    episode = bisect.bisect_right(data.current_stops[source], local)
                    frame = local - (data.current_stops[source][episode - 1] if episode else 0)
                    record = data.sources[source].records[episode]
                    failed = source == 1 and not data.sources[1].stage2_verified_outcomes[episode]
                    self.assertLess(frame, record.length - int(failed))   # never a failed final observation
                    counts[source, record.task] += 1
                self.assertEqual((len(counts), set(counts.values())), (16, {4}))

    def data(self):
        return RealTransitions(EpisodeSource([30, 40]), EpisodeSource([30, 40], [True, False]), reward_smoothing=SMOOTHING)

    def test_paired_frames_balance_sources_keep_terminal_quota_and_resume(self):
        samplers = [PairedFrames(self.data(), seed=7, rank=r, world_size=8) for r in range(8)]
        saved = copy.deepcopy(samplers[0].state_dict())
        batches = [s.sample(32) for s in samplers]
        first = batches[0]
        self.assertEqual(first['td_anchor'].tolist(), [True, False] * 16)
        self.assertEqual(int(first['source_id'].sum()), 16)  # 8 expert pairs + 8 eval pairs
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

    def test_task_balanced_roots(self):
        tasks = ['a', 'b']
        data = RealTransitions(EpisodeSource([30, 40], tasks=tasks), EpisodeSource([30, 40], [True, False], tasks=tasks))
        sampler = TaskBalancedFrames(data, tasks=tasks, seed=3)
        ids = sampler.sample_indices(64)
        expert = ids < data.source_lengths[0]
        self.assertEqual(int(expert.sum()), 32)
        # Expert task a occupies indices [0, 30); eval task a occupies [70, 100).
        self.assertEqual(int((ids < 30).sum()), 16)
        self.assertEqual(int(((ids >= 70) & (ids < 100)).sum()), 16)
        with self.assertRaises(ValueError):
            sampler.sample_indices(30)
        with self.assertRaises(ValueError):
            TaskBalancedFrames(data, tasks=['a', 'c'])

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
                                       gamma_step=.99, reward_smoothing=SMOOTHING)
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


class WorldValueOnlyTests(unittest.TestCase):
    def test_discounted_reward_matches_the_definition(self):
        for n in (2, 17, 29, 95):
            raw = [math.exp(-.5 * ((n - 1 - t) / 16.) ** 2) if n - 1 - t <= 48 else 0. for t in range(n)]
            raw = [x / sum(raw) for x in raw]
            for t in range(n):
                for window in (0, min(t, 7), min(t, 16)):
                    start = t - window
                    expected = sum(.99 ** i * raw[start + 1 + i] for i in range(window))
                    actual = discounted_reward(t, n, True, gamma_step=.99, smoothing=SMOOTHING, window=window)
                    self.assertAlmostEqual(actual, expected, places=13)
                    self.assertEqual(discounted_reward(t, n, False, gamma_step=.99, smoothing=SMOOTHING,
                                                       window=window), 0.)

    def test_chunk_rewards_compose_to_the_per_step_discounted_return(self):
        rewards = [smooth_terminal_reward(i, 65, True, **SMOOTHING) for i in range(1, 65)]
        chunks = [discounted_reward(t, 65, True, gamma_step=.99, smoothing=SMOOTHING) for t in (16, 32, 48, 64)]
        self.assertAlmostEqual(sum(.99 ** (16 * j) * r for j, r in enumerate(chunks)),
                               sum(.99 ** i * r for i, r in enumerate(rewards)), places=12)

    def test_transitions_label_interval_rewards_and_disable_action_imitation(self):
        data = WorldValueTransitions(EpisodeSource([40]), EpisodeSource([40], [True]), gamma_step=.99, reward_smoothing=SMOOTHING)
        anchor, successor = data.pair(30)  # expert frame 30 -> endpoint 39 (partial tail)
        self.assertEqual((int(anchor['reward_window']), int(successor['reward_window'])), (16, 9))
        self.assertAlmostEqual(float(successor['reward_target']),
                               discounted_reward(39, 40, True, gamma_step=.99, smoothing=SMOOTHING, window=9), places=6)
        self.assertAlmostEqual(float(anchor['td_discount']), .99 ** 9, places=6)
        self.assertEqual(float(anchor['td_endpoint_cont']), 0.)
        self.assertEqual(float(anchor['action_loss_mask']), 0.)

    def fixture(self):
        model, batch = paired_fixture()
        configure_world_value_only(model)
        model.set_reward(DISCOUNTED_REWARD)
        batch.update(reward_window=torch.tensor([0, 16]), td_discount=torch.tensor([.99 ** 16, .99 ** 9]),
                     td_endpoint_cont=torch.ones(2))
        return model, batch

    def test_value_target_uses_successor_reward_and_detached_successor_value(self):
        _, batch = self.fixture()
        value = torch.tensor([2., 3.], requires_grad=True)
        target = value_target(value, batch, gamma_step=.99)
        self.assertAlmostEqual(float(target), .4 + .99 ** 16 * 3, places=6)
        self.assertFalse(target.requires_grad)
        # The anchor's own reward label does not enter its target.
        altered = dict(batch, reward_target=torch.tensor([[.999], [.4]]))
        self.assertTrue(torch.equal(target, value_target(value, altered, gamma_step=.99)))
        with self.assertRaises(ValueError):
            value_target(value, batch, gamma_step=.98)
        batch['cont'][1] = 0
        batch['td_endpoint_cont'][0] = 0  # successful terminal successor: reward kept, no bootstrap
        self.assertAlmostEqual(float(value_target(value, batch, gamma_step=.99)), .4, places=6)

    def test_objective_has_no_actor_term_and_frozen_parameters_do_not_drift(self):
        model, batch = self.fixture()
        frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
        self.assertTrue(any(n.startswith('policy_expert.action_head') for n in frozen))
        outputs = []

        def hook(module, args, kwargs, prediction):
            for key in ('action', 'image', 'future_state', 'reward', 'cont', 'value'):
                getattr(prediction, key).retain_grad()
            outputs.append(prediction)

        handle = model.register_forward_hook(hook, with_kwargs=True)
        weights = dict(DEFAULT_LOSS_WEIGHTS, action_loss=0., q_loss=0.)
        reward_window = RewardWindow(batch['reward_target'], alpha=.5, mode='linear_mse',
                                     sample_mask=batch['current_loss_mask'])
        with patch('wac.train.objectives.paired_td.action_mse_per_root', side_effect=AssertionError('no actor loss')):
            loss, terms = weighted_step(model, batch, weights=weights, gamma=.99, reward_window=reward_window,
                                        paired_window=PairedLossWindow([batch], device='cpu'), **training_kwargs())
        handle.remove()
        self.assertEqual(float(terms['action_loss']), 0)
        self.assertEqual(float(terms['q_loss']), 0)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=.01)
        loss.backward()
        prediction = outputs[-1]
        self.assertIsNone(prediction.action.grad)
        for key in ('image', 'future_state', 'reward', 'cont', 'value'):
            self.assertGreater(float(getattr(prediction, key).grad.abs().max()), 0, key)
        self.assertEqual(float(prediction.value.grad[1].abs().max()), 0.)  # the successor V is a detached target
        self.assertGreater(float(model.txt_in.weight.grad.abs().max()), 0)  # the backbone is adapted
        optimizer.step()
        for name, p in model.named_parameters():
            if name in frozen:
                self.assertTrue(torch.equal(frozen[name], p), name)


class PairedObjectiveTests(unittest.TestCase):
    def step(self, batch, model, *, reward_alpha=.5, cont_alpha=None, weights=None):
        torch.manual_seed(99)
        reward_window = RewardWindow(batch['reward_target'], alpha=reward_alpha, mode='linear_mse',
                                     sample_mask=batch['current_loss_mask'])
        cont_window = None
        if cont_alpha is not None:
            cont_window = ContinuationWindow(batch['cont'], sample_mask=continuation_mask(batch, 'cpu'),
                                             alpha=cont_alpha)
        return weighted_step(model, batch, weights=weights, gamma=.99, reward_window=reward_window,
                             paired_window=PairedLossWindow([batch], device='cpu'), cont_window=cont_window,
                             **training_kwargs())

    def test_td_target(self):
        successor = torch.tensor([3., 4.], requires_grad=True)
        target = td_target(torch.tensor([1., 0.]), torch.tensor([0., 1.]), successor)
        torch.testing.assert_close(target, torch.tensor([1., 3.96]))
        self.assertFalse(target.requires_grad)

    def test_all_seven_terms_and_anchor_only_value_loss(self):
        model, batch = paired_fixture()
        total, terms = self.step(batch, model)
        self.assertEqual(set(terms), {'action_loss', 'image_loss', 'future_state_loss', 'reward_loss', 'cont_loss',
                                      'value_loss', 'q_loss'})
        self.assertTrue(torch.isfinite(total))
        self.assertEqual(float(terms['action_loss']), 0.)  # rollout rows are never imitated
        self.assertEqual(float(terms['q_loss']), 0.)
        with self.assertRaises(ValueError):
            self.step(dict(batch, reward_target=torch.tensor([[1.5], [.4]])), model)

    def test_reward_and_continuation_balancing_change_only_their_own_term(self):
        model, batch = paired_fixture()
        batch['reward_target'] = torch.tensor([[.2], [0.]])  # one Gaussian-support row, one zero row
        batch['cont'] = torch.tensor([[1.], [0.]])
        batch['episode_success'] = torch.tensor([True, True])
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
            window = RewardWindow(target, alpha=alpha, mode='linear_mse')
            expected = alpha * error[target > 0].mean() + (1 - alpha) * error[target == 0].mean()
            torch.testing.assert_close(window.loss(prediction, target), expected)
            self.assertAlmostEqual(window.finish()['reward/loss'], float(expected), places=6)
        torch.testing.assert_close(RewardWindow(target, alpha=None, mode='linear_mse').loss(prediction, target),
                                   error.mean())
