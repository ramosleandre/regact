# Code World Model (optional)

A Code World Model (CWM) is Python code that represents the environment's state, reconstructs observations and predicts the effects of actions. Writing one is optional. This document describes the form the framework can check, the check, and what a checked CWM is useful for.

**What the check tells you:** whether your CWM reproduces exactly every observation recorded so far. Passing it shows the CWM agrees with the known evidence; it does not prove that you have understood every situation in the game.

If framework tools are available directly, invoke them by name. Otherwise use the terminal commands shown in this document.

## 1. Write these four files

| File in `world_model/` | Required definition | Meaning |
|---|---|---|
| `model_state.py` | `State` | Your compact state representation, preferably a dataclass. |
| `model_initial_state.py` | `get_initial_state(obs) -> State` | Build the State from the first observation of an episode. |
| `model_render.py` | `render(state) -> dict` | Reconstruct the complete observation dictionary. |
| `model_transition.py` | `step(state, action) -> State` | Predict the State after one game-format action. It must carry everything later observations depend on, including what the screen does not show. |

Use normal workspace imports, e.g. `from world_model.model_state import State` or `from world_model.model_transition import step`; the framework makes the workspace root importable in scripts and submitted code. Callbacks must be repeatable for identical inputs and must not mutate their inputs. `step` predicts the game; it never contacts the real environment.

A world model computes observations from the game's rules. Do not copy recorded observations or transitions into your code and look them up (by action history, by observation id, by frame): such a table predicts nothing new and is not allowed. The game's static content you read from the data (level layouts, sprites, colours) may be written into code.

The complete observation contains `frame`, `reward`, `is_done`, `available_actions` and `info`. Preserve all of them, including nested metadata, frame shape and list order. JSON dictionary key order is irrelevant. `obs["info"]["milestones"]` lists events produced by the action leading to this observation; an empty list means no event. The list is not cumulative.

## How the State is carried

An *episode* begins at an environment start, or at a framework reset command when the game has one, and runs until the next one. `get_initial_state` builds the State from the episode's first observation; from there the State evolves through `step`, one recorded action at a time. Completing a level, and a reset that is a game action, are ordinary actions: `step` predicts them, and the State carries through them. Later observations can depend on things the screen does not show, and `step` carries them.

Example of hidden state: a door that opens after its switch has been pressed three times, with nothing on screen counting the presses. One frame cannot tell how many presses are left. Keep a `presses` field in the State: `get_initial_state` sets it to 0, `step` adds 1 on every press and resets it when a level completes, and `render` draws the door from it.

States may use JSON-compatible values, tuples and instances of classes defined in submitted Python modules. Dictionary keys cannot begin with `@` (reserved encoding). Use compact fields and reusable rules/constants rather than keeping a full grid in every State. The size counted is the number of UTF-8 bytes of the State as compact JSON with sorted keys (no spaces), where a tuple becomes `{"@tuple":[...]}` and an instance of your classes becomes `{"@class":"module:Qualname","fields":{...}}`, so class and field names count; observations are measured the same way. It is not Python source size or process memory.

## 2. Check it

Run __UPDATE__ with no arguments. It reads your current `world_model/` code and replays every recorded episode in time order:

1. **Episode start:** `state = get_initial_state(first observation)`, and `render(state)` must equal that observation.
2. **Every recorded action:** `state = step(state, action)`, and `render(state)` must equal the next recorded observation. An episode stops at its first divergence: the State after it is unreliable.
3. **Repeatability:** callbacks give the same results on repeated identical inputs (checked on a sample of calls).
4. **Compactness:** `sum(serialized State bytes) / sum(serialized observation bytes)` must be strictly below **__SIZE_RATIO__**, and so must each single State divided by the larger of its own observation and the average observation. States that grow along an episode (visited sets, action logs) fail.__STATE_ALLOWANCE__

The check costs one tool call and no game action, and a refusal costs nothing else. It never changes what `RunController` may do.

## 3. Read the result

| `status` | Meaning |
|---|---|
| `Accepted` | All checks finished and passed. This version becomes your accepted CWM. |
| `Refused` | Checks finished but some failed. The counterexamples say where. |
| `Incomplete` | The check could not finish, e.g. a code error or timeout. The error says why. |

`checked` counts the episodes and steps processed, not just successful checks. `cwm_version` identifies the accepted frozen code. It is an identifier, not a quality score: it counts accepted CWMs (1, 2, 3, ...). A refused or incomplete check leaves the previously accepted version unchanged. Editing the files in `world_model/` does not change the accepted version either: only an accepted check does.

Counterexamples include evidence IDs and one of these failure types:

- `reconstruction_mismatch`: `render(get_initial_state(obs))` does not reproduce an episode's first observation.
- `prediction_mismatch`: the State carried by `step` stopped matching a recorded observation. It names the `episode_id` and `step` (actions applied in that episode). The real mistake can be earlier, when a hidden field went wrong before it showed on screen.
- `compression_ratio`: States are too large on average or for one State; size feedback includes the smallest/largest State and their observation IDs.
- `non_deterministic_model`: identical callback inputs produced different outputs.

`failures` counts failed checks; one bug can cause several. Examples are limited to __COUNTEREXAMPLES__. Their fields are described in "Reading a contradiction" below. Error text is limited to __ERROR_CHARS__ characters, retaining its beginning and end.

To understand a counterexample, start with its `details` call, `data_api.describe_diagnostic(diagnostic_id)`: the differences, your model's State before the step and the State it predicted, all bounded. `data_api.load_diagnostic(diagnostic_id)` returns the whole record and can be very large. Use `load_observations` or `load_transitions` from `data_api` with the returned IDs, and `data_api.list_episodes()` and `data_api.load_history(episode_id)` to see what happened in order. Only when a hidden field may have gone wrong before the failing step, replay the episode locally: `observations, actions = data_api.load_history(episode_id)`, `state = get_initial_state(observations[0])`, then `state = step(state, action)` for each action, checking the field you suspect.__DIAGNOSTIC_IMAGES__

__READING_A_CONTRADICTION__
## 4. Use a CWM

A CWM that passes the check is a copy of the game, as far as you have seen it, that you can run without spending real actions.

- **Test a rule before trusting it.** Write the rule into the CWM and check it: a refusal shows the first recorded step the rule gets wrong.
- **Try actions without playing them.** `framework/cwm_env.py` runs the CWM in your workspace like an environment (see "Local simulation helpers"). `make_cwm_env()` starts where your next controller starts, so you can try a sequence of actions, or search for one that reaches a State you want, and read the predicted observations.
- **Play what you found.** A controller cannot read the dataset or run a search that needs it, so prepare before the call. Either compute the action sequence in a script and play it with `ActionListController` from `framework/action_list_controller.py`, or let the controller import your CWM (`from world_model.model_transition import step`), give it the current State as a constant, and advance that State with `step` inside `act`. A controller imports the files as they are in your workspace when the call starts, not the accepted version.
- **Keep it current.** A CWM is only checked against what was recorded when you last ran the check. New observations can contradict it: check again after acting somewhere new, and repair it from the counterexample.
__COMPARISON__
## Code execution rules

Develop and inspect data freely within your workspace. Submitted CWM and controller callbacks run separately without access to the experience database, workspace, real environment or network. Pass information through their inputs and Python constants; do not call `data_api` inside submitted callbacks.

The framework saves the submitted Python files and their static local imports. External data files and dynamic local imports are not included. Use ordinary Python imports for shared code (including the provided action helpers). A submission may contain at most 256 Python files and 10 MiB of Python source.

One callback request has a __CALL_SECONDS__ second limit, including communication and serialization. This applies to imports/startup, CWM `get_initial_state`/`render`/`step`, controller creation and `act`/`is_done`. It is not a timeout on your Bash commands. Each submitted-code process has a __MEMORY_MB__ MiB memory limit. An `unlimited` value disables that particular cap; whole-task limits still apply.

Budget errors name the effective limit and value. They usually stop one operation, not the whole task. `task_stop` means the task ended. `history_complete=false` indicates an environment or recording failure: stored counts may omit actions that actually happened.

## Local simulation helpers

`framework/cwm_env.py` provides `EnvCWM` and `make_cwm_env`. Read their docstrings for arguments and examples. They use the CWM files currently in your workspace, checked or not; they do not check or submit it, update the dataset, or perform real actions.

`EnvCWM(initial_state=state)` requires an explicit State and never queries the dataset. `make_cwm_env()` instead starts where the next controller starts: in single-instance mode it rebuilds the current State from the live episode with your workspace CWM (`get_initial_state` on its first observation, then `step` through every recorded action); in multi-instance mode it uses `get_initial_state` on the original initial observation. Passing initial_state skips that lookup. Both return States from reset()/step(action), or full observation dictionaries with obs_mode=True. Reset restores the starting State without taking a real action.

`serialized_size(value)` returns the bytes the compactness check counts for a State or an observation, and `serialize(value)` the JSON text it measures.

Local execution uses the shell tool's timeout, not isolated-callback limits. Start a new script after edits. Submitted callbacks must supply a State explicitly, not load data through the factory.
