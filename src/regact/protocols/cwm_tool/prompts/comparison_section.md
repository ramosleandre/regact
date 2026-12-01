
## 5. Comparison while acting

Once a version is accepted, the framework runs it beside the real game: before each real action of a controller call it computes the accepted CWM's next State with `step` and its predicted observation with `render`, and compares that prediction with the observation the game returns. Your controller is not affected: it receives the real observation.

Every `RunController` result has a `world_model` field:

| `status` | Meaning |
|---|---|
| `none_checked` | No version has been accepted yet: nothing is compared. |
| `consistent` | The accepted version (`cwm_version`) predicted every step of this call (`steps_compared`). |
| `out_of_date` | The accepted version was contradicted. `since` names the call and the step. |

__ON_CONTRADICTION__ The result of that call holds the `counterexample` and its `differences`, read as described in "Reading a contradiction". The State is carried from the start of the episode and is never rebuilt from an observation, so after one wrong step the later predictions mean nothing: nothing more is compared, and later results repeat `out_of_date` without the counterexample. A CWM that raises an error or runs out of time on a step is out of date too, with the error in the counterexample.

The comparison uses the accepted version, not the files in your workspace, and its time is not taken from your controller's. It starts again when __UPDATE__ accepts a version: that version has then replayed everything recorded, including the steps played while the previous one was out of date.
