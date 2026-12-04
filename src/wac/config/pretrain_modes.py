"""The public pretraining schema. Each mode accepts only the parameters it consumes."""
from __future__ import annotations

from dataclasses import dataclass

from wac.model.flow import FlowConfig


def _keys(obj, name, required, optional=()):
    if not isinstance(obj, dict):
        raise ValueError(f"{name} must be a JSON object")
    missing = set(required) - obj.keys()
    unknown = obj.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(f"{name}: missing {sorted(missing)}, unknown {sorted(unknown)}")


def _shift_key(mode, weighting):
    if mode == "shifted_uniform":
        return "shift"
    if mode == "pi05_beta":
        # The bell weight is normalized over a shifted grid, even under Beta time sampling.
        return "weight_grid_shift" if weighting == "bell" else None
    raise ValueError(f"Unknown flow training mode {mode!r}")


def flow_config(obj, name):
    _keys(obj, name, ("training", "inference", "num_train_timesteps"))
    train, infer = obj["training"], obj["inference"]
    if not isinstance(train, dict):
        raise ValueError(f"{name}.training must be a JSON object")
    key = _shift_key(train.get("mode"), train.get("weighting"))
    _keys(train, f"{name}.training", ["mode", "weighting"] + ([key] if key else []))
    _keys(infer, f"{name}.inference", ("steps", "shift"), ("refine_last_steps",))
    return FlowConfig(training_time_sampling=train["mode"], training_loss_weighting=train["weighting"],
                      train_shift=train[key] if key else 1., num_train_timesteps=obj["num_train_timesteps"],
                      infer_shift=infer["shift"], num_inference_steps=infer["steps"],
                      refine_last_steps=infer.get("refine_last_steps", 1))


def flow_record(flow):
    train = dict(mode=flow.training_time_sampling, weighting=flow.training_loss_weighting)
    key = _shift_key(train["mode"], train["weighting"])
    if key:
        train[key] = flow.train_shift
    return dict(training=train, inference=dict(steps=flow.num_inference_steps, shift=flow.infer_shift,
                                               refine_last_steps=flow.refine_last_steps),
                num_train_timesteps=flow.num_train_timesteps)


@dataclass(frozen=True)
class TemporalDifference:
    mode: str
    discount: float | None = None

    @classmethod
    def from_json(cls, td):
        mode = td.get("mode") if isinstance(td, dict) else None
        if mode == "off":
            _keys(td, "objectives.td", ("mode",))
            return cls(mode)
        if mode not in ("step_cost", "reward_bootstrap"):
            raise ValueError(f"Unknown objectives.td.mode {mode!r}")
        key = "discount_per_step" if mode == "step_cost" else "discount_per_pair"
        _keys(td, "objectives.td", ("mode", key))
        discount = td[key]
        if type(discount) not in (float, int) or not 0 < discount <= 1 or (mode == "step_cost" and discount == 1):
            raise ValueError(f"Invalid objectives.td.{key} for {mode}: {discount!r}")
        return cls(mode, discount)

    def to_json(self):
        if self.mode == "off":
            return {"mode": "off"}
        key = "discount_per_step" if self.mode == "step_cost" else "discount_per_pair"
        return {"mode": self.mode, key: self.discount}


def objective_fields(obj):
    _keys(obj, "objectives", ("loss_weights", "reward", "td"), ("cont_balance_alpha",))
    td, reward = obj["td"], obj["reward"]
    fields = {"loss_weights": obj["loss_weights"], "cont_balance_alpha": obj.get("cont_balance_alpha")}
    fields["td"] = TemporalDifference.from_json(td)
    mode = reward.get("mode") if isinstance(reward, dict) else None
    if mode == "off":
        _keys(reward, "objectives.reward", ("mode",))
        if fields["loss_weights"].get("reward_loss") != 0 or td["mode"] == "reward_bootstrap":
            raise ValueError("reward mode off requires zero reward_loss and no reward bootstrap")
    elif mode in ("linear_mse", "bce"):
        _keys(reward, "objectives.reward", ["mode", "aggregation"] + (["smoothing"] if mode == "linear_mse" else []),
              ("balance_alpha",))
        fields.update(reward_prediction_mode=mode, reward_aggregation=reward["aggregation"],
                      reward_smoothing=reward.get("smoothing"), reward_balance_alpha=reward.get("balance_alpha"))
    else:
        raise ValueError(f"Unknown objectives.reward.mode {mode!r}")
    return fields


def objective_record(obj):
    td = obj.td.to_json()
    reward = {"mode": obj.reward_prediction_mode, "aggregation": obj.reward_aggregation}
    if obj.reward_smoothing is not None:
        reward["smoothing"] = obj.reward_smoothing
    if obj.reward_balance_alpha is not None:
        reward["balance_alpha"] = obj.reward_balance_alpha
    if not obj.loss_weights["reward_loss"] and td["mode"] != "reward_bootstrap" and reward == {"mode": "bce", "aggregation": "frame"}:
        reward = {"mode": "off"}
    record = dict(loss_weights=obj.loss_weights, reward=reward, td=td)
    if obj.cont_balance_alpha is not None:
        record["cont_balance_alpha"] = obj.cont_balance_alpha
    return record
