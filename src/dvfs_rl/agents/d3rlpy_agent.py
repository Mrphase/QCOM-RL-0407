"""d3rlpy-backed offline RL agent supporting multiple algorithms.

Supported algorithms (discrete action space):
  - DiscreteCQL      (primary offline method)
  - DiscreteBCQ
  - DQN / DoubleDQN  (online, but also works offline)
  - DiscreteSAC
  - DecisionTransformer  (future)

NOTE: d3rlpy IQL only supports continuous actions; for discrete 192-action
space, use DiscreteCQL as the recommended offline algorithm.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml

from dvfs_rl.agents.base import BaseAgent

# Algorithm registry: name → (ConfigClass, AlgoClass)
_ALGO_REGISTRY: Dict[str, tuple] = {}


def _ensure_registry() -> None:
    """Lazy-populate registry to avoid import overhead."""
    if _ALGO_REGISTRY:
        return
    try:
        import d3rlpy
        _ALGO_REGISTRY.update({
            "cql":    (d3rlpy.algos.DiscreteCQLConfig,  "DiscreteCQL"),
            "bcq":    (d3rlpy.algos.DiscreteBCQConfig,  "DiscreteBCQ"),
            "dqn":    (d3rlpy.algos.DQNConfig,          "DQN"),
            "double_dqn": (d3rlpy.algos.DoubleDQNConfig, "DoubleDQN"),
            "sac":    (d3rlpy.algos.DiscreteSACConfig,   "DiscreteSAC"),
        })
    except ImportError as e:
        raise ImportError("d3rlpy is required: pip install d3rlpy>=2.5") from e


class D3RLPYAgent(BaseAgent):
    """Unified d3rlpy agent for discrete DVFS action space."""

    def __init__(
        self,
        n_actions: int,
        obs_dim: int,
        algo: str = "cql",
        config_path: Optional[Path] = None,
        **kwargs: Any,
    ):
        super().__init__(n_actions=n_actions, obs_dim=obs_dim)
        _ensure_registry()
        self.algo_name = algo.lower()
        if self.algo_name not in _ALGO_REGISTRY:
            raise ValueError(
                f"Unknown algorithm {algo!r}. "
                f"Available: {list(_ALGO_REGISTRY.keys())}"
            )

        # Load config from YAML
        config_dict = self._load_config(config_path, algo)
        self._build_algo(config_dict)

    def _load_config(self, config_path: Optional[Path], algo: str) -> Dict[str, Any]:
        """Load training config from YAML file."""
        if config_path is not None:
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)

        # Try default path
        default = Path(f"configs/training/{algo}.yaml")
        if default.exists():
            with open(default, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)

        return {}

    def _build_algo(self, config_dict: Dict[str, Any]) -> None:
        """Instantiate d3rlpy algorithm from config."""
        import d3rlpy

        config_cls, _ = _ALGO_REGISTRY[self.algo_name]

        # Map YAML keys to d3rlpy config kwargs
        algo_params = config_dict.get("algorithm", {})
        network_params = config_dict.get("network", {})
        training_params = config_dict.get("training", {})

        # Build encoder factory if hidden_units specified
        encoder_kwargs = {}
        if "hidden_units" in network_params:
            encoder_kwargs["encoder_factory"] = d3rlpy.models.VectorEncoderFactory(
                hidden_units=network_params["hidden_units"],
                activation=network_params.get("activation", "relu"),
            )

        # Build config
        config_kwargs = {**algo_params, **encoder_kwargs}
        # Filter out unknown keys
        import inspect
        valid_params = set(inspect.signature(config_cls).parameters.keys())
        config_kwargs = {k: v for k, v in config_kwargs.items() if k in valid_params}

        algo_config = config_cls(**config_kwargs)
        self._algo = algo_config.create(device=training_params.get("device", None))
        self._training_params = training_params

    def select_action(self, obs: np.ndarray) -> int:
        """Select action using the trained policy."""
        obs_2d = obs.reshape(1, -1).astype(np.float32)
        action = self._algo.predict(obs_2d)[0]
        return int(action)

    def train_offline(self, dataset: Dict[str, np.ndarray], **kwargs: Any) -> Dict[str, float]:
        """Train from offline dataset dict (observations, actions, rewards, terminals)."""
        import d3rlpy

        observations = dataset["observations"].astype(np.float32)
        actions = dataset["actions"].astype(np.int64).flatten()
        rewards = dataset["rewards"].astype(np.float32).flatten()
        terminals = dataset["terminals"].astype(np.float32).flatten()

        d3rlpy_dataset = d3rlpy.dataset.MDPDataset(
            observations=observations,
            actions=actions,
            rewards=rewards,
            terminals=terminals,
        )

        n_steps = kwargs.get("n_steps", self._training_params.get("n_steps", 100_000))
        n_steps_per_epoch = kwargs.get(
            "n_steps_per_epoch",
            self._training_params.get("n_steps_per_epoch", 5_000),
        )

        results = self._algo.fit(
            d3rlpy_dataset,
            n_steps=n_steps,
            n_steps_per_epoch=n_steps_per_epoch,
        )

        return {"n_steps": n_steps}

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._algo.save(str(path))

    def load(self, path: Path) -> None:
        import d3rlpy
        config_cls, _ = _ALGO_REGISTRY[self.algo_name]
        self._algo = config_cls().create()
        self._algo.load(str(path))
