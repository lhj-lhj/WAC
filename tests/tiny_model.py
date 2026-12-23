"""Tiny CPU fixtures shared by the Stage2 tests."""

import torch
from flux2.model import Flux2Params

from wac.model.flow import FlowConfig
from wac.model.model import WACModel, RewardSpec

SMOOTHING = dict(kind='pre_success_gaussian', sigma_frames=16., window_frames=48, normalization='peak_one')
FRAME_REWARD = RewardSpec(mode='linear_mse', smoothing=SMOOTHING, terminal_value='zero')


def training_fixture():
    """A tiny WAC model and a two-row batch (one terminal expert row, one partially padded eval row)."""
    torch.manual_seed(291)
    params = Flux2Params(in_channels=4, context_in_dim=6, hidden_size=32, num_heads=2, depth=1,
                         depth_single_blocks=1, axes_dim=[4, 4, 4, 4], theta=2000, mlp_ratio=2.,
                         use_guidance_embed=False)
    model = WACModel(params, action_dim=14, state_dim=14, chunk_horizon=30, world_horizon=16, expert_hidden_dim=16,
                     action_expert_mlp_ratio=2., reward=FRAME_REWARD, world_q=True)
    model.set_training_phase('stage2_real_critic')
    model.enable_gradient_checkpointing()
    model.train()
    batch = dict(
        context=torch.randn(2, 3, 6), context_mask=torch.tensor([[True, True, False], [True] * 3]),
        current_latents=torch.randn(2, 4, 4), future_latents=torch.randn(2, 4, 4),
        state=torch.randn(2, 14), future_state=torch.randn(2, 14), action=torch.randn(2, 30, 14),
        reward_target=torch.tensor([[1.], [0.]]), cont=torch.tensor([[0.], [1.]]),
        cont_loss_mask=torch.ones(2), action_loss_mask=torch.tensor([1., 0.]),
        action_valid_mask=torch.tensor([[False] * 30, [True] * 5 + [False] * 25]),
        image_token_mask=torch.tensor([[True, True, False, False], [True] * 4]),
        action_dim_mask=torch.ones(2, 14, dtype=torch.bool),
        state_dim_mask=torch.ones(2, 14, dtype=torch.bool))
    return model, batch


def training_kwargs():
    """Schedulers and image grid matching :func:`training_fixture`."""
    return dict(action_scheduler=FlowConfig().training_scheduler(),
                video_scheduler=FlowConfig().training_scheduler(), world_horizon=16, grid_height=2, grid_width=2)


def paired_fixture():
    """``training_fixture`` relabelled as one (anchor, successor) pair of a policy rollout."""
    model, batch = training_fixture()
    batch.update(
        td_anchor=torch.tensor([True, False]), current_loss_mask=torch.ones(2, dtype=torch.bool),
        pair_id=torch.tensor([0, 0]), source_id=torch.tensor([1, 1]), episode_id=torch.tensor([0, 0]),
        task_id=torch.tensor([0, 0]), pair_endpoint_frame=torch.tensor([16, 16]),
        episode_success=torch.ones(2, dtype=torch.bool),
        steps_to_endpoint=torch.tensor([16, 9]), steps_to_completion=torch.tensor([25, 9]),
        frame_index=torch.tensor([0, 16]), action_loss_mask=torch.zeros(2), cont=torch.ones(2, 1),
        reward_target=torch.tensor([[.2], [.4]]))
    batch['action_valid_mask'] = torch.arange(30) < batch['steps_to_completion'][:, None]
    batch['future_state'][0] = batch['state'][1]
    batch['future_latents'][0] = batch['current_latents'][1]
    return model, batch


class EpisodeSource:
    """Scalar-feature episodes for sampling tests: the state and latent of a frame are its global index.

    Without ``outcomes`` the source is the expert (every episode succeeds, actions are supervised);
    with them it is a set of sealed policy rollouts.
    """

    def __init__(self, lengths, outcomes=None, tasks=None):
        self.expert = outcomes is None
        self.outcomes = [True] * len(lengths) if self.expert else list(outcomes)
        tasks = tasks or ['task'] * len(lengths)
        self.records = [type('Record', (), {'length': n, 'task': t})() for n, t in zip(lengths, tasks)]
        self.episode_stops = torch.tensor(lengths).cumsum(0).tolist()
        self.episode_starts = [stop - n for stop, n in zip(self.episode_stops, lengths)]
        if not self.expert:
            self.stage2_verified_outcomes = self.outcomes

    def open(self):
        pass

    def __len__(self):
        return self.episode_stops[-1]

    def __getitem__(self, index):
        episode = next(i for i, stop in enumerate(self.episode_stops) if index < stop)
        t = index - self.episode_starts[episode]
        last = self.records[episode].length - 1
        end = self.episode_starts[episode] + min(t + 16, last)
        final_success = self.outcomes[episode] and t == last
        return dict(state=torch.tensor([float(index)]), future_state=torch.tensor([float(end)]),
                    current_latents=torch.tensor([[float(index)]]), future_latents=torch.tensor([[float(end)]]),
                    action=torch.ones(30, 1), context=torch.zeros(2, 1), context_mask=torch.ones(2, dtype=torch.bool),
                    action_valid_mask=torch.arange(30) + t < last, action_loss_mask=torch.tensor(float(self.expert)),
                    reward_target=torch.tensor([float(final_success)]), cont=torch.tensor([float(not final_success)]),
                    cont_loss_mask=torch.tensor(1.), task_id=torch.tensor(episode),
                    episode_id=torch.tensor(episode), frame_index=torch.tensor(t))


TASKS = ('click_mouse', 'fold_glasses')
