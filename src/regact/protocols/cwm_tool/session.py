"""The CWM as an optional tool: acting never needs one, and the controller reads the observation.

Three coordinators over the cwm one, which keeps the world_model/ contract and the check:
- cwm_tool: UpdateCodeWorldModel answers, and nothing else changes;
- cwm_tool_with_feedback: real steps are also compared with the last accepted CWM while it
  stands, and its first contradiction is reported in the call's result;
- cwm_tool_with_stop: as above, and that contradiction ends the call.
"""

from __future__ import annotations

from typing import Any

from regact.protocols.cwm import limits as budgets
from regact.protocols.cwm.session import Coordinator
from regact.protocols.cwm.validation import check_observation
from regact.protocols.cwm.worker import WorkerError
from regact.protocols.managed.prompting import reset_commands
from regact.protocols.managed.session import EXPLORATION, ModelMismatch, public_evidence

NONE_CHECKED, CONSISTENT, OUT_OF_DATE = "none_checked", "consistent", "out_of_date"
_OUT_OF_DATE_EVENT = "cwm_out_of_date"


def commands(compares: bool, stops: bool) -> dict[str, str]:
    run = "Run a fresh controller from controller.py"
    if compares:
        run += ", comparing real steps with your last accepted CWM"
    if stops:
        run += " and stopping at the first contradiction"
    return {
        "RunController": run + ".",
        "UpdateCodeWorldModel": "Check world_model/ against all recorded real experience.",
    }


class ToolCoordinator(Coordinator):
    protocol_name = "cwm_tool"
    initial_phase = EXPLORATION
    gated = False
    compares = False
    stops = False  # a contradicted step ends the controller call

    # Where the accepted CWM was first contradicted; None while it stands (or none is accepted).
    out_of_date: dict[str, Any] | None = None

    @property
    def commands(self):
        run, check = commands(self.compares, self.stops).items()
        return dict([run, *reset_commands(self.config, self.problem).items(), check])

    def after_restore(self):
        super().after_restore()
        self.phase = EXPLORATION
        last = self.store.last_event("cwm_accepted", _OUT_OF_DATE_EVENT)
        self.out_of_date = last[1] if last and last[0] == _OUT_OF_DATE_EVENT else None

    def exploration_model(self):
        """The accepted CWM to compare real steps with, while one stands."""
        if not self.compares or self.accepted is None or self.out_of_date is not None:
            return None
        return self.root / "bundles" / self.accepted["bundle"]

    def open_model(self, stack, model, clock):
        if model is None:
            return None
        # Its own clock: the comparison never uses up the controller's time.
        seconds = self.options.execution.max_seconds_per_RunController
        try:
            return stack.enter_context(
                self.worker(model, seconds, clock=budgets.AgentClock(seconds))
            )
        except WorkerError as exc:
            self._failed = exc
            return None

    def controller_input(self, worker, obs):
        return obs

    def begin_exploration(self):
        super().begin_exploration()
        self._compared = 0
        self._failed: WorkerError | None = None  # the CWM could not predict the step
        self._contradiction: ModelMismatch | None = None  # this call's, for its result

    def predict(self, worker, state, action):
        if worker is None or self.out_of_date is not None:
            return None
        try:
            if self.current_state is None:
                self.current_state = self.live_state(worker)
            self.next_state = worker.call("step", state=self.current_state, action=action)
            return check_observation(worker.call("render", state=self.next_state))
        except ModelMismatch as exc:  # on a step recorded outside this call, e.g. a reset
            self._contradicted(exc)
        except WorkerError as exc:
            self._failed = exc
        return None

    def check_prediction(self, predicted, obs, evidence):
        if self._failed is not None and self.out_of_date is None and self.accepted is not None:
            failed, self._failed = self._failed, None
            error = budgets.truncate_error(str(failed), self.options.feedback.max_error_chars)
            exc = ModelMismatch(
                "model_error", None, obs, {**public_evidence(evidence), "error": error}
            )
        elif predicted is None:
            return
        else:
            try:
                super().check_prediction(predicted, obs, evidence)
                self._compared += 1
                return
            except ModelMismatch as mismatch:
                exc = mismatch
        self._contradicted(exc)
        if self.stops:
            raise exc

    def _contradicted(self, exc: ModelMismatch) -> None:
        assert self.accepted is not None
        self.running = self.current_state = None
        self._contradiction = exc
        self.out_of_date = {
            "cwm_version": self.accepted["cwm_version"],
            "reason": exc.kind,
            "call_id": self.active_request,
            **{k: v for k, v in exc.evidence.items() if k in ("transition_id", "observation_id")},
        }
        self.event(_OUT_OF_DATE_EVENT, **self.out_of_date)

    def after_valid_run(self):
        if self.accepted is not None and self.out_of_date is None:
            super().after_valid_run()

    def annotate_run(self, result):
        if not self.compares:
            return
        if self._contradiction is not None and "counterexample" not in result:
            self.report_contradiction(self._contradiction, result)
        result["world_model"] = self._status()

    def _status(self) -> dict[str, Any]:
        if self.accepted is None:
            return {"status": NONE_CHECKED}
        version = self.accepted["cwm_version"]
        if self.out_of_date is None:
            return {"status": CONSISTENT, "cwm_version": version, "steps_compared": self._compared}
        new = self._contradiction is not None
        return {
            "status": OUT_OF_DATE,
            "cwm_version": version,
            **({"steps_compared": self._compared} if new else {}),
            "since": {k: v for k, v in self.out_of_date.items() if k != "cwm_version"},
            "message": (
                f"Accepted CWM version {version} "
                + (
                    "was contradicted in this call; see `counterexample`."
                    if new
                    else "was contradicted earlier and is no longer compared."
                )
                + " The comparison starts again when UpdateCodeWorldModel accepts a version."
            ),
        }

    def update(self) -> dict[str, Any]:
        result = super().update()
        if result.get("accepted"):
            self.out_of_date = None
        return result


class FeedbackCoordinator(ToolCoordinator):
    protocol_name = "cwm_tool_with_feedback"
    compares = True


class StopCoordinator(FeedbackCoordinator):
    protocol_name = "cwm_tool_with_stop"
    stops = True
