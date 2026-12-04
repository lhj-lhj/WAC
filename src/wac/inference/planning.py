"""Euler actor sampling and one-step world-model planning at a shared observation."""
import torch

from wac.model.flow import inference_sigmas
from wac.model.inference import encode_observation, image_geometry, policy_forward, world_velocity
from wac.model.padding import mask_value
from wac.model.position_ids import TARGET_IMAGE_TIME_ID, image_position_ids


def sample_action(actor, batch, prefix, generator):
    state = batch["state"]
    x = torch.randn(1, actor.chunk_horizon, actor.action_dim, device=state.device, generator=generator)
    x = mask_value(x, batch, "action")
    clean = torch.zeros_like(x) if actor.policy_expert.with_q else None
    times = inference_sigmas(actor.inference.flow, device=x.device)
    for t, next_t in zip(times, times[1:]):
        velocity, *_ = policy_forward(actor, cache=prefix, noisy_action=x, timestep=t.expand(1), clean_action=clean)
        x = mask_value(x + (next_t - t) * velocity.float(), batch, "action")
    return x


def score_endpoints(world, observation, candidates, generator):
    """Roll each candidate to its chunk endpoint; share initial world noise for a fair comparison."""
    count = len(candidates)
    batch = {key: tensor.expand(count, *tensor.shape[1:]) for key, tensor in observation.items()}
    state = batch["state"]
    prefix = encode_observation(world, batch, candidates[:, :world.world_horizon].to(state))

    def shared_noise(shape, kind):
        noise = torch.randn(1, *shape, device=state.device, generator=generator).to(state)
        return mask_value(noise.expand(count, *shape), batch, kind)

    x = shared_noise((1, world.state_dim), "state")
    z = shared_noise(batch["current_latents"].shape[1:], "image")
    time_coord = torch.full((count,), TARGET_IMAGE_TIME_ID, device=state.device, dtype=torch.long)
    ids = image_position_ids(count, **image_geometry(batch, world.image_layout),
                             time_coord=time_coord, device=state.device)
    times = inference_sigmas(world.inference.world_flow or world.inference.flow, device=state.device)
    for t, next_t in zip(times, times[1:]):
        dx, dz = world_velocity(world, cache=prefix, noisy_state=x, noisy_image=z, future_ids=ids,
                                timestep=t.expand(count))
        x = mask_value((x.float() + (next_t - t) * dx.float()).to(state), batch, "state")
        z = mask_value((z.float() + (next_t - t) * dz.float()).to(state), batch, "image")
    if not (torch.isfinite(x).all() and torch.isfinite(z).all()):
        raise FloatingPointError("Nonfinite world prediction")
    endpoint = encode_observation(world, dict(batch, state=x[:, 0], current_latents=z))
    dummy = state.new_zeros(count, world.chunk_horizon, world.action_dim)
    _, value, _ = policy_forward(world, cache=endpoint, noisy_action=dummy, clean_action=dummy,
                                 timestep=state.new_zeros(count))
    return value.float().reshape(count)


@torch.inference_mode()
def choose(actor, world, observation, *, mode, candidates, actor_rng, planning_rng,
           world_state=None, world_actions=None):
    """Candidate zero uses a separate RNG stream, shared by Direct and WM planning."""
    if mode not in ("direct", "wm-planning") or candidates < 1:
        raise ValueError("Expected direct or wm-planning and at least one candidate")
    prefix = encode_observation(actor, observation)
    first = sample_action(actor, observation, prefix, actor_rng)
    if not torch.isfinite(first).all():
        raise FloatingPointError("Nonfinite actor proposal")
    if mode == "direct":
        return first[0], 0, None
    proposals = torch.cat([first] + [
        sample_action(actor, observation, prefix, planning_rng) for _ in range(candidates - 1)
    ])
    if not torch.isfinite(proposals).all():
        raise FloatingPointError("Nonfinite actor proposal")
    world_obs = observation if world_state is None else dict(observation, state=world_state)
    model_actions = proposals if world_actions is None else world_actions(proposals)
    scores = score_endpoints(world, world_obs, model_actions, planning_rng)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Nonfinite endpoint value")
    selected = int(scores.argmax())
    return proposals[selected], selected, scores
