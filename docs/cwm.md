# Code World Model protocol (v6)

The `cwm` protocol asks a coding agent to maintain an explicit, executable explanation of an unknown game. The agent implements a compact State representation and rules that reconstruct observations and predict actions. Regact validates these rules against recorded experience, then checks them during real interaction.

Select `protocol=cwm features=none`. **v6** describes this protocol design; it is not a configuration value. Start with [Managed execution](managed_protocols.md) for the shared vanilla/CWM controller, lifecycle, reset, dataset and budget behavior. This page describes the additional CWM requirements.

## Workflow

```mermaid
flowchart TD
    A[Framework collects initial random experience] --> B[Modeling Phase]
    B --> C[UpdateCodeWorldModel]
    C -->|Refused or incomplete| B
    C -->|Accepted| D[Acting Phase]
    D --> E[RunController]
    E -->|New contradiction or CWM error| B
    E -->|Ordinary call completion| D
    E -->|Full game solved or task limit| F[Task ends]
```

There is no agent-facing phase 0. The initial dataset is read through the same API as all later experience. The two phases are the **Modeling Phase** and the **Acting Phase**.

In single-instance mode, the environment remains where initial collection or the last controller left it, including while the agent repairs its CWM. Every `RunController` still creates a fresh controller object. Multi-instance mode starts each call from a fresh reset instead.

## Agent workspace

The common files include `controller.py`, `framework/commands.py`, `framework/data_api.py`, the action-list controller helper, and configured game helpers. CWM additionally supplies:

```text
docs/
  modeling_phase.md
  acting_phase.md
world_model/
  __init__.py
  model_state.py
  model_initial_state.py
  model_render.py
  model_transition.py
```

With `protocol.workspace_helpers_enabled=true` (default), the agent also gets `framework/cwm_env.py`. With `protocol.planner.enabled=true` (default false), it gets `goal.py`, `docs/plan_in_CWM.md`, and the `PlanInCWM` command.

The system prompt gives the workflow and actual file inventory. The generated phase documents explain implementation and feedback, while `framework/data_api.py` documents data access through docstrings. `world_model/` is agent-owned. There is no generated `CWM_INTERFACE.md` or direct environment client.

## Modeling Phase

### Implement four definitions

| File | Definition | Purpose |
|---|---|---|
| `world_model/model_state.py` | `State` | A compact representation, usually a dataclass |
| `world_model/model_initial_state.py` | `get_initial_state(obs) -> State` | Build the State from the first observation of an episode |
| `world_model/model_render.py` | `render(state) -> dict` | Reconstruct the complete observation |
| `world_model/model_transition.py` | `step(state, action) -> State` | Predict the State after one problem-format action, carrying hidden state too |

An **episode** begins at an environment start or a framework reset command and runs until the next one. `get_initial_state` builds the State from the episode's first observation, and `step` carries it from there, through level completions and in-game resets (ARC's RESET action) too, including what the screen does not show. This lets a CWM model hidden state, such as a budget counter shown at lower resolution than it counts, which a function of the current observation alone cannot.

The design assumes three things about the game:

1. It is a **deterministic POMDP**: it may have hidden state, but transitions and observations involve no randomness.
2. **The first observation of an episode determines the whole game state**, hidden part included. In-game resets are ordinary actions for this reason: sc25 keeps the player's facing across a RESET without showing it, so only `step` can carry it.
3. The start is fixed. `get_initial_state` takes the observation as input, so several distinct start observations are also supported.

Under these, an episode's first observation and the actions taken since determine every later observation, which is what validation replays.

Normal package imports work, for example `from world_model.model_state import State`. Callbacks must be repeatable and must not mutate their inputs. `step` predicts the environment; it does not contact it.

States can contain JSON-compatible values, tuples and instances of classes defined in submitted Python modules. Dictionary keys beginning with `@` are reserved by serialization. Serialization includes class and field names, so state byte size differs from source size and Python memory use.

### Validate against all recorded evidence

```bash
python framework/commands.py UpdateCodeWorldModel
```

The command has no arguments. It snapshots the current CWM and static local Python imports, then replays every recorded episode in time order:

```text
state = get_initial_state(o_0)                             render(state) == o_0
for each recorded (a_t, o_t):  state = step(state, a_t)    render(state) == o_t
Repeatability: identical callback inputs must produce identical outputs (episode starts, every 10th step)
```

An episode stops at its first divergence, since the State after it is unreliable; validation reports one counterexample per distinct diverging history: episodes that repeat a history already reported end there without another counterexample. Episodes that share a first observation and an action prefix (multi_instance runs, or the same sequence replayed after a reset) reuse the validated States of the shared prefix; only States at such shared points are kept in memory. The validation record stores the wall time and the agent-code time of each validation. The agent-code budget is the larger of `max_seconds_per_UpdateCodeWorldModel` and `max_seconds_per_UpdateCodeWorldModel_per_1000_steps` per 1,000 recorded steps.

Equality covers the **complete observation**: `frame`, `reward`, `is_done`, `available_actions` and `info`, including nested values, dimensions and list order. JSON dictionary key order does not matter. A correct-looking image can still have incorrect reward or metadata.

The compactness condition is:

```text
sum(serialized State bytes over the validated States)
--------------------------------------------------- < protocol.threshold_max_state_obs_size_ratio
sum(serialized observation bytes they render)
```

The default threshold is **0.5**, strictly. The ratio of the single largest State must also stay below it, so States that grow along an episode fail. A State of at most `protocol.max_state_bytes_always_allowed` bytes (default 256) passes whatever the ratio: on games with small observations (a Sokoban level is about 400 bytes) the ratio alone would refuse even a minimal State. On failure, feedback includes the smallest/largest state sizes and their observation IDs. Python source/constants are not counted in this ratio.

### Unknown cells (`protocol.allow_unknown_cells`, off by default)

With this option `render` may put `"UNKNOWN"` in place of any value inside `frame`: that part is skipped by every comparison (validation, the check of each real step, the frozen evaluation) and the rest stays exact. `reward`, `is_done`, `available_actions` and `info` cannot be unknown. When `frame` is a list of frames, `"UNKNOWN_FRAMES"` as its first element stands for any number of leading frames, so `["UNKNOWN_FRAMES", last_frame]` predicts only the last frame of an animation, whatever the frame count. The mask comes from the State alone, and the State is still carried by `step` with no resynchronisation: an unknown part that later influences a known cell fails there as a `prediction_mismatch`.

Two costs keep it honest. Among the frame cells whose value changes at least once in the checked observations, at most `protocol.threshold_max_unknown_cells_ratio` (90 % by default) may be unknown (failure `unknown_cells`; static background is neither charged nor credited). While no cell has changed yet, the cap applies to all the cells of the frame (`share_of_all_cells`), so a first model cannot leave the whole frame unknown. The unknown parts of an observation are subtracted from the observation bytes of the compactness ratio. The validation summary reports `unknown_cells`. Nothing prevents a planner goal or a controller from reading a State field that only unknown cells would have checked. Code: `protocols/cwm/unknown.py`.

### Interpret validation feedback

| `status` | Meaning |
|---|---|
| `Accepted` | Validation finished and all checks passed; enter the Acting Phase |
| `Refused` | Validation finished with failed checks; inspect counterexamples and repair |
| `Incomplete` | Validation could not finish, for example due to code/resource errors |

`checked` reports how much evidence was processed, not only successful checks. `cwm_version` identifies the accepted frozen code and `dataset_version` the evidence checked. These are identifiers, not scores; `cwm_version` counts accepted CWMs (1, 2, 3, ...). A refused/incomplete replacement does not replace the previously accepted snapshot.

Failure types include reconstruction mismatches (an episode's first observation), prediction mismatches (the carried State stopped matching; named by episode and step), compression failure, and non-repeatable CWM callbacks. Feedback points to episode/step/observation/transition/diagnostic IDs. `data_api.load_history(episode_id)` gives the recorded order. Structural differences are bounded by `protocol.feedback.max_diff_items`; `differences_omitted` appears only when additional differences exist. Full diagnostic evidence remains readable through the data API.

A `phase_change` field in the command result announces transitions. The agent can run real controllers only during the Acting Phase. Editing accepted CWM files or their imported dependencies requires another successful validation before real execution. Editing only a controller or local test script does not, unless the CWM itself imports that file.

## Acting Phase

The agent writes `controller.py`, with a module docstring describing the experiment and `get_controller()` returning an object implementing `act(state)` and `is_done(state)`. `is_done` may always return `False`. An optional `objective_reached(state)` reports a subgoal independently of stopping.

```bash
python framework/commands.py RunController
```

There is **no preliminary simulated episode and no novelty requirement** for real execution. For each action, the framework:

1. Gives the controller the current State: `get_initial_state(starting observation)` in multi_instance, or the State carried across calls in single_instance (after a reset, `get_initial_state` of the reset observation, checked against it). After an acceptance, that carried State is the end of validation's replay of the live episode.
2. Checks whether the fresh controller wants to stop; otherwise calls `act(state)`.
3. Computes the CWM's next State with `step` and its predicted observation with `render`.
4. Executes the real action and records the actual transition.
5. Compares predicted and actual observations; on a match the predicted State becomes the current State and its size is checked.

A prediction computation error prevents that action from being taken. A wrong prediction is detected **after** the real action, so its consequence remains in the live environment and the evidence is retained.

The first CWM contradiction stops the call and returns the agent to the Modeling Phase. Ordinary completion leaves it in the Acting Phase. Code/resource errors are reported separately from evidence that a game rule is wrong; follow the result's `phase_change` field for whether revalidation is needed. Controller failures receive worst performance metrics while preserving already recorded experience.

New observations can reveal a contradiction, but a familiar predicted observation can also be useful evidence. Neither `actual_novel_observations` nor the controller's `goal_achieved` is an external measure of game success. The problem supplies performance metrics and the full-game completion predicate.

Explicit reset commands work in either phase. The next RunController checks `render(get_initial_state(reset observation))` against the reset observation; a mismatch returns the agent to the Modeling Phase. See [reset semantics](managed_protocols.md#explicit-resets).

## Local simulation

The optional `framework/cwm_env.py` exposes `EnvCWM` and `make_cwm_env`. The agent may write other local tests freely.

```python
from framework.cwm_env import make_cwm_env

env = make_cwm_env()  # the State the next real controller starts from
state = env.reset()
# action = ...       # choose a valid game action for this State
# next_state = env.step(action)
```

The factory reads `controller_start_observation_id`: current observation in single-instance mode, original initial observation in multi-instance mode. Alternatively pass an explicit State with `make_cwm_env(initial_state=state)` or `EnvCWM(initial_state=state)`. `obs_mode=True` returns rendered observation dictionaries. Resetting this local environment returns to its supplied initial State; it does not reset the real game.

Local simulation uses **current workspace code**, not necessarily the accepted frozen CWM. It does not validate code, collect real experience, spend real actions or change phase. It runs as an agent script under the shell/backend timeout, rather than the framework's isolated-callback limits. A successful local simulation is useful debugging evidence, not framework acceptance.

## Optional planner

The planner is disabled by default. Enable `protocol.planner.enabled=true` to expose `PlanInCWM`; it is a helper, not a required stage before `RunController`.

1. Write a goal description in `goal.py`'s module docstring.
2. Define `achieved(state) -> bool` and optionally `utility(state) -> float` in `[0, 1]`.
3. Run `python framework/commands.py PlanInCWM` with no arguments.
4. Inspect the returned candidate and, if useful, import its `ACTIONS` into an `ActionListController` instance in `controller.py`.
5. Call `RunController` separately to apply it to the real environment.

If utility is absent, it is `float(achieved(state))`. An achieved goal must have utility 1; utility 1 alone does not imply achievement. Callbacks must be repeatable and non-mutating.

The current algorithm is **breadth-first search (BFS)**. It starts from the same lifecycle-dependent observation as the next controller, without taking a real action. It enumerates the problem's available actions, including coordinate actions where defined. It maximizes **endpoint utility**, then minimizes action-list length; it does not sum rewards along the path. Utility ranks candidates but does not guide the BFS expansion order.

The planner still requires a candidate to visit at least one predicted observation outside the dataset. This filter applies to planning, **not** to direct `RunController`. A bounded search can return a useful partial candidate. `goal_achieved` and `optimality_proven` are independent: inspect both warnings. No candidate within the search bounds does not prove the goal impossible in the real game.

Plans are saved under `plans/plan_<index>.py`. They are predictions from a particular accepted CWM and starting observation. Reconsider them after changing the CWM or moving the live environment. The planner never automatically submits its result.

## The CWM as an optional tool (`protocol=cwm_tool`, `cwm_tool_with_feedback`, `cwm_tool_with_stop`)

Three protocols keep the `world_model/` contract and the `UpdateCodeWorldModel` check of `protocol=cwm`, on the workflow of `protocol=vanilla`: there are no phases, acting never needs a CWM, and the controller receives the observation. They separate what `cwm` does at once:

| Protocol | The check exists as a command | Real steps are compared with the accepted CWM | A contradiction |
|---|---|---|---|
| `vanilla` | no | no | - |
| `cwm_tool` | yes | no | - |
| `cwm_tool_with_feedback` | yes | yes | is reported in the call's result |
| `cwm_tool_with_stop` | yes | yes | ends the controller call; the next call is allowed |
| `cwm` | yes | yes | ends the call and returns to the Modeling Phase |

The check's rules are those of `cwm`. Its answer changes nothing else: a refusal leaves the previous accepted version in place, and `RunController` runs with no accepted version, with a refused one, and with `world_model/` files edited since the last acceptance. A controller that imports `world_model` gets the workspace files, not the accepted version.

With the comparison, every `RunController` result has a `world_model` field: `none_checked`; `consistent` with the version and the steps compared in the call; or `out_of_date` with where the accepted version was first contradicted. The call in which that happens also carries the `counterexample` and `differences`, as a `cwm` contradiction does. Nothing is compared after it, since the State is carried from the episode's start and cannot be rebuilt from an observation, until `UpdateCodeWorldModel` accepts a version. A CWM that raises or runs out of time on a step is out of date with reason `model_error`; the action is played. The accepted CWM runs on its own time budget (`execution.max_seconds_per_RunController`), not the controller's.

The store records each change in a `cwm_out_of_date` event (version, reason, call, transition) beside the existing `cwm_accepted`, and each call's status in its exploration record. The agent reads one document, `docs/world_model.md`. `protocol.stochastic`, `protocol.allow_unknown_cells` and the planner are refused with these protocols. Code: `protocols/cwm_tool/`.

`protocol=cwm_tool_after_level1` is `cwm` until the controller call in which the first level is completed (games with levels only), and `cwm_tool_with_feedback` from the end of that call to the end of the task, with the same dataset, accepted CWM and conversation. The agent gets `cwm`'s prompt and workspace; that call's result adds a `protocol_change` text describing the new rules, and the framework rewrites its own files (`framework/`, `docs/world_model.md` in place of the two phase documents), never `controller.py` or `world_model/`. If the call ended on a contradiction, the accepted version starts out of date. The switch is a `switched_to_cwm_tool` event, which a resume reads back.

## Random games (`protocol=cwm_stochastic`)

`step(state, action, choose)` names its random choices; a recorded step is accepted when some values of them reproduce it exactly (its explanation), and each explanation costs bits, reported but never refusing. The controller receives the State of that explanation, and may also sample futures of the accepted CWM while it plays (`rollout` and `sample_step` in `framework/cwm_stochastic.py`, within the controller's time limit). Episodes are independent, which makes two settings available: `execution.n_validation_workers` checks them in parallel (4 in `cwm_stochastic.yaml`; the summary is the one a single worker gives), and `execution.recheck_counterexamples_first` starts a check after a refusal with its counterexamples' episodes and stops at a failure there. The agent's document is `docs/modeling_phase.md`, section "Stochastic world model"; Crafter is the test bed ([envs/crafter.md](envs/crafter.md)).

## Additional CWM parameters

For shared collection, execution, data, feedback and task settings, see the [complete shared parameter tables](managed_protocols.md#shared-protocol-parameters). These additional defaults come from [cwm.yaml](../src/regact/conf/protocol/cwm.yaml).

| Full parameter | Default | Meaning |
|---|---|---|
| `protocol.threshold_max_state_obs_size_ratio` | `0.5` | Strict upper bound on aggregate serialized State/observation size ratio |
| `protocol.max_state_bytes_always_allowed` | `256` | A State of at most this many serialized bytes passes whatever the ratio (games with small observations); `null` disables it |
| `protocol.allow_unknown_cells` | `false` | `render` may answer `"UNKNOWN"` for parts of the frame (see Unknown cells) |
| `protocol.threshold_max_unknown_cells_ratio` | `0.9` | With `allow_unknown_cells`, the largest share of the changing frame cells a CWM may leave unknown |
| `protocol.workspace_helpers_enabled` | `true` | Supply the local environment helper `framework/cwm_env.py` |
| `protocol.execution.max_seconds_per_UpdateCodeWorldModel` | `90` | Time spent in submitted code during one validation: world-model callbacks plus their module imports. Store reads and comparisons are not charged |
| `protocol.execution.max_seconds_per_UpdateCodeWorldModel_per_1000_steps` | `30` | The same budget per 1,000 recorded steps; a validation gets the larger of the two, so long runs are not refused for length |
| `protocol.planner.enabled` | `false` | Expose planner command, goal template and guide |
| `protocol.planner.algorithm` | `bfs` | Only implemented search algorithm |
| `protocol.planner.max_seconds_per_planner_call` | `30` | Whole planner operation, including startup and goal evaluation |
| `protocol.planner.max_cwm_calls_per_planner_call` | `10000` | CWM `get_initial_state`/`step`/`render` calls |
| `protocol.planner.max_nodes_per_planner_call` | `10000` | Stored search states, including start |
| `protocol.planner.max_depth_per_planner_call` | `100` | Maximum action-list length |

All `max_*` options accept `null`. Goal evaluations consume time but not the CWM-call counter. Callback/memory/task limits still apply. With planning enabled, a finite planner depth cannot exceed a finite `protocol.max_actions_per_RunController`.

## Studying a run

In `make viz`, use **Conversation** to follow commands and load the recorded real trajectory next to each `RunController` result. **CWM** provides dataset counts, phase history, validation evidence, counterexamples, episodes and optional plans. See [Experiments](experiments.md#the-visualizer) for the complete viewer guide and storage layout.

Real playback reconstructs frames from recorded observation occurrences, preserving repeated IDs. Predicted plan playback re-executes saved actions in the frozen CWM, not a new search or a real environment. Runtime/source checks can refuse replay when the required implementation no longer matches. No persistent video is required for either path.

Read feedback and metadata alongside pictures: images alone do not show reward mismatches, milestone semantics or hidden state. The agent's workspace can have changed since a submission; use the frozen code and recorded version associated with the operation when analyzing it.

## Scientific and operational limitations

- **Acceptance is in-sample consistency.** Passing all checks does not prove the rules generalize. A CWM can memorize observed cases in Python constants. Isolation prevents runtime database access, but cannot prevent the agent embedding previously read data. The size ratio measures State encoding, not conceptual quality or source complexity.
- **Novelty is not understanding.** A timer or combinatorial visual change can produce many unique observations without learning a new mechanism. Evaluate task progress, hypotheses tested and successful repairs alongside novelty.
- **The three assumptions are checked through one observable consequence.** The same first observation and the same actions must give the same observations. When an episode repeats a recorded history and then sees a different result, the framework stops the task with `observation_determinism_violation`: the game is random, or something hidden survived a reset, and no CWM of this form can model either. The check never raises a false alarm but only fires when a history is repeated. The same observation and action leading to different successors is expected with hidden state and is not a violation.
- **Hidden state must be carried by `step`.** MiniGrid's hidden step counter affects terminal reward and truncation, and ARC games can hide counters too: the State needs a field for them.
- **Search and compute affect the experiment.** BFS can spend its budget enumerating a large action space; default planning is off. CWM overhead differs from vanilla even at identical real-action budgets.
- **Exploration scores are not held-out evaluation.** Neither CWM nor vanilla runs an independent final policy test. Best observed progress is not evidence of robust performance across new seeds.

Shared operational limits include finite snapshots/transport, growing evidence storage, native environment calls that cannot be forcibly interrupted like worker callbacks, and no automatic crash recovery. See [Managed execution](managed_protocols.md#code-isolation-and-practical-limits).

### Deferred work

These are possible future changes, not current options:

- Continuing for a bounded number of actions after a contradiction; exploration stops immediately.
- Planner redesign, reusable local planning functions, richer action selection, and arbitrary planner starting States.
- An ablation that permits exploration without prior validation.
- Crash/resume support, dataset pruning/quotas and further analysis plots.

Persistent single-instance interaction, vanilla, explicit resets, per-call conversation playback and optional local simulation are already implemented. They are not deferred items.
