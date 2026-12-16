## 1. Play actions

Run `python framework/commands.py Act '<actions>'` with a JSON list of actions in the game's format, for example `python framework/commands.py Act '[1, 1, 3]'`.__ACTION_CAP__ The command uses the accepted, frozen CWM. If its source files or imported dependencies have changed, the command refuses to start: run `UpdateCodeWorldModel` first.

The command follows the task lifecycle described in your instructions: it continues the live environment in single-instance mode and starts fresh in multi-instance mode. At each step:

1. Take the current State: `get_initial_state(starting observation)` in multi-instance mode, or the State carried from earlier calls in single-instance mode (after a framework reset command, `get_initial_state` of the reset observation).
2. Take the next action of your list and compute the CWM's next State with `step` and its predicted observation with `render`.
3. Execute the action in the real environment, record the transition and compare the actual observation with the prediction. If they match, the predicted State becomes the current State; compactness is checked on it.
4. Stop at the first contradiction, the end of your list, game end or limit. The actions after a stop are not played.

If the CWM cannot compute a prediction, the action is not executed: repair the reported error and revalidate. An incorrect prediction is recorded as a counterexample after executing the action.

