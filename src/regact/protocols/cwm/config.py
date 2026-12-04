"""CWM settings. Unknown keys fail rather than silently changing an experiment."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PlannerConfig:
    enabled: bool = False
    algorithm: str = "bfs"
    max_seconds_per_planner_call: float | None = 30
    max_cwm_calls_per_planner_call: int | None = 10000
    max_nodes_per_planner_call: int | None = 10000
    max_depth_per_planner_call: int | None = 100


@dataclass
class ExecutionConfig:
    max_seconds_per_call: float | None = 5  # wall time of one callback
    # The two command budgets count only time in submitted code (see limits.AgentClock). The
    # command's wall time adds framework work, so the agent's shell timeout must cover both.
    # A validation gets the larger of the two, so long recorded runs are not refused for length.
    max_seconds_per_UpdateCodeWorldModel: float | None = 90
    max_seconds_per_UpdateCodeWorldModel_per_1000_steps: float | None = 30
    max_seconds_per_RunController: float | None = 90
    max_memory_mb: int | None = 2048  # MiB
    # Stochastic CWMs only, whose episodes are independent: workers checking episodes at once.
    n_validation_workers: int = 1
    # After a refusal, check its counterexamples' episodes first and stop at a failure there.
    recheck_counterexamples_first: bool = False


@dataclass
class FeedbackConfig:
    max_counterexamples: int | None = 5
    max_diff_items: int | None = 6  # values listed per field
    max_diff_regions: int | None = 4  # regions listed per grid
    max_diff_changes: int | None = 4  # colour changes listed per region
    max_crop_cells: int | None = 64  # largest region shown as a crop
    max_error_chars: int | None = 1000
    max_controller_error_chars: int | None = 200  # a controller's error and its invalid action


@dataclass
class DataApiConfig:
    max_items: int | None = 100
    max_response_bytes: int | None = 2097152


@dataclass
class CwmConfig:
    exp_buffer: bool = True  # recorded experience readable through data_api
    policy_programs: bool = True  # act through controller programs (false: the Act command)
    n_unique_observations_in_initial_collection: int = 1  # 1 = no random actions
    max_actions_per_initial_collection: int | None = 1000
    max_seconds_per_initial_collection: float | None = 30
    threshold_max_state_obs_size_ratio: float = 0.5
    max_state_bytes_always_allowed: int | None = 256  # a State this small passes whatever the ratio
    allow_unknown_cells: bool = False  # render may leave parts of the frame unpredicted (unknown.py)
    threshold_max_unknown_cells_ratio: float = 0.9  # share of the changing frame cells
    max_actions_per_RunController: int | None = 100
    n_tmp_images_saved_per_exploration: int = 0
    workspace_helpers_enabled: bool = True
    one_command_per_tool_call: bool = True
    # CWM-stochastic: step(state, action, choose) names its random choices; a recorded step is
    # explained by values of those choices, and costs -log2 of their probability, in bits.
    stochastic: bool = False
    max_nodes_per_explanation: int | None = 2000  # step runs searched to explain one transition
    max_surprise_bits_per_choice: float | None = 10  # a choice value this unlikely stops the call
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    feedback: FeedbackConfig = field(default_factory=FeedbackConfig)
    data_api: DataApiConfig = field(default_factory=DataApiConfig)

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> CwmConfig:
        values = dict(raw)
        for key, typ in (
            ("planner", PlannerConfig),
            ("execution", ExecutionConfig),
            ("feedback", FeedbackConfig),
            ("data_api", DataApiConfig),
        ):
            values[key] = typ(**dict(values.get(key) or {}))
        config = cls(**values)
        if config.planner.algorithm != "bfs":
            raise ValueError("protocol.planner.algorithm supports only 'bfs'")

        def validate(items: dict[str, Any], prefix: str) -> None:
            for key, value in items.items():
                if isinstance(value, dict):
                    validate(value, prefix + key + ".")
                elif key.startswith("max_") and value is None:
                    continue
                elif key in (
                    "exp_buffer",
                    "policy_programs",
                    "workspace_helpers_enabled",
                    "one_command_per_tool_call",
                    "enabled",
                    "stochastic",
                    "allow_unknown_cells",
                    "recheck_counterexamples_first",
                ):
                    if type(value) is not bool:
                        raise ValueError(f"{prefix}{key} must be a boolean")
                elif key == "n_tmp_images_saved_per_exploration":
                    if type(value) is not int or value < 0:
                        raise ValueError(f"{prefix}{key} must be a nonnegative integer")
                elif key != "algorithm":
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                        or value <= 0
                    ):
                        raise ValueError(f"{prefix}{key} must be a positive finite number")
                    if (
                        not any(word in key for word in ("seconds", "ratio", "bits"))
                        and not isinstance(value, int)
                    ):
                        raise ValueError(f"{prefix}{key} must be an integer")

        validate(dataclasses.asdict(config), "protocol.")
        if config.execution.n_validation_workers > 1 and not config.stochastic:
            raise ValueError(
                "protocol.execution.n_validation_workers > 1 needs protocol.stochastic=true: "
                "a deterministic check reuses States across episodes"
            )
        if not config.exp_buffer:
            raise ValueError(
                "protocol=cwm needs protocol.exp_buffer=true: the CWM is built from, and "
                "validated against, the recorded experience"
            )
        if config.threshold_max_state_obs_size_ratio >= 1:
            raise ValueError("protocol.threshold_max_state_obs_size_ratio must be < 1")
        if config.threshold_max_unknown_cells_ratio > 1:
            raise ValueError("protocol.threshold_max_unknown_cells_ratio must be <= 1")
        if (
            config.planner.enabled
            and config.max_actions_per_RunController is not None
            and (
                config.planner.max_depth_per_planner_call is not None
                and config.planner.max_depth_per_planner_call > config.max_actions_per_RunController
            )
        ):
            raise ValueError("planner depth cannot exceed protocol.max_actions_per_RunController")
        return config
