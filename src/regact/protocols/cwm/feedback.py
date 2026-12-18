"""Agent-facing CWM feedback. Full execution/provenance records stay in the store."""

from __future__ import annotations

import json
from typing import Any

from regact.config.schema import LimitsConfig
from regact.protocols.cwm.config import CwmConfig
from regact.protocols.cwm.ids import format_id_ranges

FAILURES = {
    "reconstruction_mismatch": "render does not reproduce the first observation of an episode",
    "prediction_mismatch": "the State carried by step stopped matching a recorded observation",
    "compression_ratio": "the serialized states are too large, on average or for one state",
    "non_deterministic_model": "a callback returned different outputs for identical input",
    "unknown_cells": "render leaves too many of the changing frame cells UNKNOWN",
}
ENDINGS = {
    "solved": "The full game is solved; the task has ended.",
    "interrupted": "The task was interrupted; no further work will run.",
    "observation_determinism_violation": (
        "The same episode start and the same actions produced different real outcomes. This "
        "protocol requires a deterministic game; the task has stopped."
    ),
    "initial_observation_mismatch": (
        "A fresh reset did not reproduce the fixed starting observation; the task has stopped."
    ),
    "environment_or_storage_failure": (
        "The environment or experience recording failed. History may be "
        "incomplete; the task has stopped to avoid repeating uncertain actions."
    ),
    "framework_failure": "A framework failure stopped the task. This is not a controller failure.",
    "initial_collection_failure": "Dataset preparation failed before the agent could start.",
}
REASONS = {
    "plan_exhausted": "The action list finished.",
    "actions_played": "All the actions were played.",
    "controller_done": "The controller requested the end of this call.",
    "goal_achieved": "The controller's goal predicate is true in the real environment.",
    "controller_call_time_limit": "This controller call used up its submitted-code time limit.",
    "environment_done": "The environment ended the episode. Use an available reset command before continuing.",
    "reset_environment": "The environment was reset.",
    "reset_level": "The current level restarted; completed levels are preserved.",
    "prediction_mismatch": (
        "Reality contradicted a predicted observation. Inspect the counterexample."
    ),
    "reconstruction_mismatch": (
        "The CWM cannot reconstruct the observation this call started from (after a reset, the "
        "parsed or reset State). Inspect the counterexample."
    ),
    "compression_ratio": (
        "The state-size ratio exceeded the acceptance threshold on new experience."
    ),
    "surprise": (
        "The last step was explained by the CWM, but one of its choices took a value the CWM "
        "called very unlikely. The CWM is still accepted; see `surprise`."
    ),
    "controller_error": (
        "The controller failed. The actions it played are kept; repair controller.py."
    ),
    "model_error": (
        "The CWM failed while processing real experience. Inspect the error and validate a repair."
    ),
    "invalid_action": (
        "The environment rejected an action. The actions before it were played; the rest were not."
    ),
}


_SUMMARY_CHARS = 400
_LINE_CHARS = 120  # a dict or list whose compact form fits on one line is printed on one line


def format_feedback(value: dict[str, Any]) -> str:
    """Readable tool text, shared by native delivery and the terminal bridge: indented JSON
    whose small parts stay on one line, so the text is short and still valid JSON."""
    return _layout(value, 0)


def _layout(value: Any, depth: int) -> str:
    flat = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(", ", ": "))
    if not isinstance(value, (dict, list)) or not value or 2 * depth + len(flat) <= _LINE_CHARS:
        return flat
    pad, inner = "  " * depth, "  " * (depth + 1)
    if isinstance(value, dict):
        items = [
            f"{inner}{json.dumps(k, ensure_ascii=False)}: {_layout(v, depth + 1)}"
            for k, v in value.items()
        ]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    items = [inner + _layout(v, depth + 1) for v in value]
    return "[\n" + ",\n".join(items) + "\n" + pad + "]"


def _plain(value: Any) -> str:
    """A value for a sentence inside a JSON string: no quotes to escape."""
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": ")).replace('"', "")


def mismatch_summary(example: dict[str, Any], differences: dict[str, Any] | None) -> str:
    """One sentence naming the step and what differs, for the message line agents read first."""
    where = f"at step {example['step']}" if "step" in example else ""
    if "action" in example:
        where += f" (action {_plain(example['action'])})"
    parts = []
    for entries in (differences or {}).values():
        for e in entries:
            if "regions" in e:
                n = len(e["regions"]) + (
                    int(e["other_regions"].split()[0]) if "other_regions" in e else 0
                )
                parts.append(
                    f"{e['where']} differs in {n} region{'s' * (n > 1)} "
                    f"({e['cells_differing']} cells)"
                )
            elif "shape" in e:
                parts.append(f"{e['where']} has the wrong shape")
            elif "where" in e:
                parts.append(
                    f"{e['where']} predicted {_plain(e['predicted'])}, "
                    f"observed {_plain(e['observed'])}"
                )
    text = where.strip()
    if parts:
        text += (": " if text else "") + "; ".join(parts)
    return text[: _SUMMARY_CHARS - 3] + "..." if len(text) > _SUMMARY_CHARS else text


def budget(reason: str, c: CwmConfig, limits: LimitsConfig) -> dict[str, Any] | None:
    mapping = {
        "max_actions_per_RunController": (
            c.max_actions_per_RunController,
            "actions per call",
        ),
        "max_actions_per_episode": (
            limits.max_actions_per_episode,
            "actions per episode",
        ),
        "real_action_limit": (
            limits.max_actions_per_task,
            "actions across the task, including dataset preparation and explicit resets",
        ),
        "walltime_limit": (
            limits.max_seconds_per_task,
            "seconds per task",
        ),
        "controller_call_time_limit": (
            c.execution.max_seconds_per_RunController,
            "seconds of controller and CWM code per call",
        ),
        "search_memory_limit": (
            c.execution.max_memory_mb / 4 if c.execution.max_memory_mb is not None else None,
            "MiB of serialized search records (a quarter of the process memory limit)",
        ),
    }
    if reason.startswith("max_") and hasattr(getattr(c, "planner", None), reason):
        value = getattr(c.planner, reason)
        unit = (
            "seconds"
            if "seconds" in reason
            else "CWM callbacks"
            if "calls" in reason
            else "states"
            if "nodes" in reason
            else "actions of search depth"
        )
        mapping[reason] = (value, unit + " per planner call")
    if reason not in mapping:
        return None
    value, unit = mapping[reason]
    if reason == "search_memory_limit":
        return {
            "value": c.execution.max_memory_mb,
            "unit": "MiB per isolated Python process",
            "search_queue_max_bytes": c.execution.max_memory_mb * 1024 * 1024 // 4
            if c.execution.max_memory_mb is not None
            else None,
        }
    return {"value": value, "unit": unit}


def present(name: str, r: dict[str, Any], c: CwmConfig, limits: LimitsConfig) -> dict[str, Any]:
    """Project trusted results into the small public interface; never mutate stored records."""
    if r.get("error_type") == "cwm_source_changed":
        return {"status": "Refused", "message": r["error"]}
    out: dict[str, Any]
    error = r.get("error")
    if name == "UpdateCodeWorldModel":
        status = (
            "Accepted" if r.get("accepted") else "Refused" if r.get("complete") else "Incomplete"
        )
        message = (
            "CWM accepted against the current dataset."
            if status == "Accepted"
            else (
                "CWM refused: " + "; ".join(FAILURES.get(k, k) for k in r.get("failures", {})) + "."
                if status == "Refused"
                else "Validation did not finish. Correct the reported problem and submit again."
            )
        )
        if r.get("stopped_at_first_episodes"):
            message += (
                " The check started with the episodes of your previous counterexamples and stopped"
                " at this failure; the other episodes were not checked."
            )
        out = {
            "status": status,
            "message": message,
            "checked": {
                "episodes": r.get("episodes_checked", 0),
                "steps": r.get("steps_checked", 0),
            },
        }
        if r.get("cwm_version") is not None:
            out["cwm_version" if status == "Accepted" else "previously_accepted_cwm_version"] = r[
                "cwm_version"
            ]
        if "compression_ratio" in r.get("failures", {}):
            out["state_size"] = {
                "state_bytes": r["state_bytes"],
                "observation_bytes": r["observation_bytes"],
                "ratio": round(r["state_obs_size_ratio"], 3),
                "required_below": c.threshold_max_state_obs_size_ratio,
            }
            for key in ("smallest_state", "largest_state", "largest_ratio_state"):
                if key in r:
                    out["state_size"][key] = {
                        k: round(v, 3) if k == "ratio" else v for k, v in r[key].items()
                    }
        for key in ("unknown_cells", "failures", "counterexamples", "counterexamples_omitted"):
            if r.get(key):
                out[key] = r[key]
        if status == "Accepted" and r.get("bits"):
            out["bits"] = r["bits"]
        if "counterexamples" in out:
            out["counterexamples"] = [
                {k: round(v, 3) if k == "ratio" else v for k, v in e.items()}
                for e in out["counterexamples"]
            ]
        first = (r.get("counterexamples") or [{}])[0]
        if status == "Refused" and "differences" in first:
            out["message"] += " First counterexample " + mismatch_summary(
                first, first["differences"]
            )
            if first.get("explained_by_previous_version"):
                out["message"] += "; your previously accepted CWM predicted this step"
            out["message"] += "."
    elif name == "PlanInCWM":
        found = r.get("candidate_found", False)
        out = {"status": "Incomplete" if error else "Plan found" if found else "No plan found"}
        out["message"] = (
            "Planning failed; inspect the error."
            if error
            else (
                f"Planner found a plan as a {r['n_actions']}-length action list "
                f"in the Code World Model. Saved at {r.get('path')}. "
                + (
                    "Submit an ActionListController instance using this plan "
                    "with RunController to apply it in the real environment."
                    if c.policy_programs
                    else "Play these actions with Act to apply them in the real environment."
                )
            )
            if found
            else (
                "No path with a new predicted observation was found within this search. "
                + (
                    "Try another goal or write a controller directly."
                    if c.policy_programs
                    else "Try another goal or choose the actions yourself."
                )
            )
        )
        for key in ("path", "cwm_version", "elapsed_seconds", "n_states_searched"):
            if key in r:
                out[key] = round(r[key], 5) if key == "elapsed_seconds" else r[key]
        if found:
            out.update(
                goal_achieved=r["achieved"],
                utility=r["utility"],
                optimality_proven=r["optimality_proven"],
            )
            if not r["achieved"]:
                out["message"] += (
                    " Warning: this is a partial plan; it does not reach the requested goal."
                )
            if not r["optimality_proven"]:
                out["message"] += " Warning: search stopped before optimality could be established."
        if r.get("search_stop_reason"):
            out["search_stop_reason"] = r["search_stop_reason"]
    else:
        reason = r.get("stop_reason", "")
        out = {
            "status": "Incomplete" if error else "Completed",
            "message": REASONS.get(
                reason, "The call finished." if not error else "The call failed; inspect the error."
            ),
        }
        if reason:
            out["stop_reason"] = reason
        if r.get("exploration_id") is not None:
            out["call_id"] = r["exploration_id"]
        for key in (
            "protocol_change",
            "cwm_version",
            "real_actions",
            "actual_novel_observations",
            "episode_id",
            "current_observation_id",
            "world_model",
            "diagnostic_id",
            "counterexample",
            "differences",
            "new_milestones",
            "bits",
            "surprise",
        ):
            if key == "diagnostic_id" and "counterexample" in r:
                continue  # the counterexample names the call that loads it
            if key in r and (key != "new_milestones" or r[key]):
                out[key] = r[key]
        if reason.startswith("reset_"):
            out.pop("real_actions", None)  # a reset is not counted in the score
        if reason == "prediction_mismatch" and "real_actions" in r:
            n = r["real_actions"]
            out["message"] = (
                f"Reality contradicted a predicted observation after {n} action"
                + ("s" * (n != 1))
                + " of this call"
            )
            if "differences" in r and "counterexample" in r:
                out["message"] += ", " + mismatch_summary(r["counterexample"], r["differences"])
            out["message"] += ". Inspect the counterexample."
        if r.get("new_milestones"):
            out["message"] = (
                "New real milestones: "
                + "; ".join(f"{m['name']} ({m['kind']})" for m in r["new_milestones"])
                + ". "
                + out["message"]
            )
        for key in ("observation_ids", "transition_ids"):
            if key in r:
                out[key] = format_id_ranges(r[key])
        if r.get("image_observation_ids"):
            out["observation_images"] = "tmp/images/obs_id_<n>.png for <n> in " + format_id_ranges(
                r["image_observation_ids"]
            )
        if r.get("image_preview_error"):
            out["image_preview_error"] = r["image_preview_error"]
        if r.get("objective_reached") is not None:
            out["goal_achieved"] = r["objective_reached"]
        if "metrics" in r:
            # A controller error scores the call as zero, but the game kept its progress: tell the
            # agent where the game is, not the score.
            out["metrics"] = r.get("observed_metrics_before_error", r["metrics"])
        if r.get("history_complete") is False:
            out["history_complete"] = False
            out["real_actions_recorded"] = out.pop("real_actions", 0)
            out.pop("metrics", None)
            out["message"] = (
                "History is incomplete. The recorded action count may undercount actions "
                "that actually happened. The task has stopped; do not retry real "
                "execution."
            )
    if error:
        callback = r.get("error_context", {}).get("callback")
        if r.get("error_type") == "InvalidActionError":
            error = (
                "Invalid action"
                + (" from the controller" if name != "Act" else "")
                + ". The environment rejected it: "
                + error
            )
        elif callback in ("get_initial_state", "render", "step"):
            error = f"CWM {callback} failed: {error}"
        elif callback in ("act", "is_done", "controller_init"):
            error = f"Controller {callback} failed: {error}"
        if callback and "MemoryError" in error:
            error = error.rstrip().rstrip(":") + (
                f". Each controller or CWM process may use at most {c.execution.max_memory_mb} MiB."
            )
        elif callback and ("ConnectError" in error or "Connection refused" in error):
            error = error.rstrip().rstrip(".") + (
                ". Your controller runs isolated: it cannot use "
                + ("data_api, " if c.exp_buffer else "")
                + "the network or the framework commands. Give it what it needs as constants or "
                "in the Python files it imports."
            )
        out["error"] = {
            "type": "execution_stopped"
            if r.get("error_type") == "worker_exit"
            else r.get("error_type", "error"),
            "message": error,
            **r.get("error_context", {}),
        }
        if r.get("diagnostic_id"):
            out["diagnostic_id"] = r["diagnostic_id"]
    reason = r.get("search_stop_reason") or r.get("stop_reason") or ""
    if limit := budget(reason, c, limits):
        out["budget"] = limit
        if out.get("message") == "The call finished.":
            out["message"] = f"The call stopped at its limit of {limit['value']} {limit['unit']}."
    if r.get("exit_reason"):
        reason = r["exit_reason"]
        out["task_stop"] = {
            "reason": reason,
            "message": ENDINGS.get(reason, "The task has ended: " + reason.replace("_", " ") + "."),
        }
        if limit := budget(reason, c, limits):
            out["task_stop"]["budget"] = limit
        if reason == "interrupted":
            out["message"] = "Operation interrupted; partial results are not an acceptance verdict."
    if r.get("phase_change"):
        out["phase_change"] = f"{r['phase_change']['from']} -> {r['phase_change']['to']}"
    if r.get("error_type") == "request_conflict":
        # Retry identifiers and conflicts belong to transport logs, not agent work.
        out = {
            "status": "Incomplete",
            "message": "The command could not be started because of an internal delivery error. No new execution occurred.",
        }
    if "error" in out:  # right under the message, where output cut by head still shows it
        out = {k: out[k] for k in ("status", "message", "error") if k in out} | out
    return out


def render_feedback(name: str, r: dict[str, Any], c: CwmConfig, limits: LimitsConfig) -> str:
    """Render every framework result as indented JSON, without execution banners."""
    return format_feedback(present(name, r, c, limits))


STOPPED = {
    "controller_done": "the controller stopped",
    "goal_achieved": "the controller's goal was reached",
    "plan_exhausted": "the action list finished",
    "actions_played": "all actions played",
    "invalid_action": "invalid action",
    "environment_done": "the environment ended the episode",
    "controller_call_time_limit": "controller time limit",
    "controller_error": "controller error",
}


def summary_line(name: str, r: dict[str, Any], c: CwmConfig, limits: LimitsConfig) -> str:
    """The one-line result printed above the observation when the experience buffer is off."""
    out = present(name, r, c, limits)
    reason = r.get("stop_reason", "")
    if name in ("RunController", "Act") and r.get("exploration_id") is not None:
        limit = budget(reason, c, limits)
        stopped = STOPPED.get(reason) or (
            f"stopped at the limit of {limit['value']} {limit['unit']}"
            if limit
            else reason.replace("_", " ")
        )
        n = r.get("real_actions", 0)
        line = f"{name} {r['exploration_id']}: {stopped} after {n} action{'s' * (n != 1)}"
    else:
        text = REASONS.get(reason, "") if reason.startswith("reset_") else out["message"]
        line = f"{name}: {text[:1].lower()}{text[1:].rstrip('.')}"
    if r.get("new_milestones"):
        line += "; milestones: " + ", ".join(m["name"] for m in r["new_milestones"])
    if "error" in out:
        line += "; error: " + out["error"]["message"]
    if "task_stop" in out:
        line += "; " + out["task_stop"]["message"]
    if r.get("image_preview_error"):
        line += "; " + r["image_preview_error"]
    return line
