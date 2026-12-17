"""Claude Code CLI adapter.

Spawns ``claude -p ... --output-format stream-json`` headless in the workdir and
maps its stream-json events to the normalized union. Auth defaults to the CLI's
own login (subscription); we never pass an API key unless one is configured.
Resume across turns uses the session id Claude reports in its ``init`` event.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from regact.agent.base import executable_paths
from regact.agent.capabilities import Capabilities
from regact.agent.cli_agent import _CliAgent
from regact.agent.events import (
    AgentError,
    AgentEvent,
    IterationComplete,
    TextDelta,
    ThinkingDelta,
    ToolCall,
    ToolResult,
    tool_result_images,
)
from regact.agent.usage import claude_usage
from regact.obs.errors import ErrorCategory
from regact.security.policy import SecurityPolicy, default_policy

_IMAGE_SUFFIXES = ("png", "jpg", "jpeg", "gif", "webp")
_CLAUDE_BASH_MAX_TIMEOUT_MS = 600_000  # Claude Code's own default ceiling for a Bash timeout
# The CLI's built-in tools a run gets (agent.args.tools replaces the list): shell and files, plus
# waiting on / stopping a command the shell moved to the background. Not sub-agents, messaging
# between sessions, scheduling, the web, or skills.
_CLAUDE_TOOLS = ("Bash", "Read", "Edit", "Write", "Monitor", "TaskStop")


def claude_deny_settings(
    workdir: str, policy: SecurityPolicy | None = None, *, deny_images: bool = False
) -> dict[str, Any]:
    """Claude-native defense-in-depth: deny Claude's file tools from reading game data.

    Backend-specific (Claude's ``.claude/settings.json``), so it lives with the adapter,
    like codex's ``--sandbox`` flags and Alan's PreToolUse hook live with theirs; the
    generic ``security/`` layer stays backend-agnostic. It governs only Claude's native
    Read tool, never arbitrary code the agent runs, so it is defense-in-depth on top of
    the OS sandbox, not a substitute for it.
    """
    from regact.problems.base import all_secret_modules

    policy = policy or default_policy()
    # Every game's packages, whatever the task: the agent can read this file, and a list naming
    # one family would name the game it plays.
    paths = {sub.rstrip("/") for sub in policy.forbidden_path_substrings}
    paths |= {module.replace(".", "/") for module in all_secret_modules()}
    deny = [f"Read(**/{path}/**)" for path in sorted(paths)]
    if deny_images:  # a text-only model rejects any request that carries an image
        deny += [f"Read(**/*.{suffix})" for suffix in _IMAGE_SUFFIXES]
    return {"permissions": {"deny": deny}}


# "You've hit your session limit - resets 7:20pm (Europe/Paris)"; weekly limits add a date
# ("resets Oct 12, 8am (Europe/Paris)").
_LIMIT_RESET = re.compile(
    r"limit.*resets\s+(?:(?P<month>[A-Za-z]{3})\s+(?P<day>\d{1,2}),?\s+)?"
    r"(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<half>am|pm)\s*\((?P<zone>[^)]+)\)",
    re.IGNORECASE,
)


# A message regact leaves for the model, delivered by a PostToolUse hook (the CLI cannot be sent
# a message in the middle of a turn). mv before cat: a note is delivered at most once.
_NOTE_FILE = "regact_note.json"
_NOTE_HOOK = (
    f'f="${{CLAUDE_CONFIG_DIR:-$HOME/.claude}}/{_NOTE_FILE}"; '
    '[ -s "$f" ] && mv "$f" "$f.sent" 2>/dev/null && cat "$f.sent"; exit 0'
)
_RUN_TOKEN_ENV = "REGACT_CLAUDE_OAUTH_TOKEN"
_RUN_TOKEN_FILE = "oauth_token"
_CLI_TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"  # what the Claude CLI itself reads
_MAC_LOG_CACHE = "Library/Caches/claude-cli-nodejs"
_KEPT_HOME_MAX_AGE_S = 14 * 24 * 3600  # a conversation kept for a resume, then never resumed
# The conversation, copied under the run's logs/ at close: what continues it once its home is gone.
_SAVED_CONVERSATION = "claude_projects"
_RESET_JUST_PASSED = timedelta(minutes=30)  # an error seen this soon after its own reset time


_MISSING = (-1.0, 0.0)


def _credential_age(path: str) -> tuple[float, float]:
    """Orders Claude credential files from stale to live: by when their access token expires,
    then, for files that state no expiry, by modification time. ``_MISSING`` for no file."""
    try:
        modified = os.path.getmtime(path)
    except OSError:
        return _MISSING
    try:
        with open(path, encoding="utf-8") as handle:
            return float(json.load(handle)["claudeAiOauth"]["expiresAt"]), 0.0
    except (OSError, ValueError, KeyError, TypeError):
        return 0.0, modified


def _replace_file(source: str, target: str) -> None:
    """Copy ``source`` over ``target`` in one step, private to the user; best effort. A target
    that already holds the same bytes is left alone."""
    temporary = f"{target}.{uuid.uuid4().hex}.tmp"
    try:
        with open(source, "rb") as new, contextlib.suppress(OSError), open(target, "rb") as old:
            if new.read() == old.read():
                return
        shutil.copyfile(source, temporary)
        os.chmod(temporary, 0o600)
        os.replace(temporary, target)
    except OSError:
        with contextlib.suppress(OSError):
            os.remove(temporary)


def limit_reset_unix(message: str, now: float) -> float | None:
    """When the usage limit in a Claude Code error message resets, as UNIX time: the next
    occurrence of the stated local time after ``now``, or that time today when it has only just
    passed (the error arrived as the limit reset). ``None`` for any other message."""
    match = _LIMIT_RESET.search(message)
    if match is None:
        return None
    try:
        zone = ZoneInfo(match["zone"].strip())
        current = datetime.fromtimestamp(now, zone)
        hour = int(match["hour"]) % 12 + (12 if match["half"].lower() == "pm" else 0)
        minute = int(match["minute"] or 0)
        reset = current.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if match["month"]:
            dated = datetime.strptime(f"{match['month']} {match['day']}", "%b %d")
            reset = reset.replace(month=dated.month, day=dated.day)
            if reset <= current:
                reset = reset.replace(year=reset.year + 1)
        elif reset <= current - _RESET_JUST_PASSED:
            reset += timedelta(days=1)
    except (ValueError, KeyError):
        return None
    return reset.timestamp()


class ClaudeAgent(_CliAgent):
    """``CodeAgent`` backed by the headless Claude Code CLI."""

    _env_drop = (
        "CLAUDE",
        "ANTHROPIC_",
        "MAX_THINKING_TOKENS",
        "BASH_DEFAULT_TIMEOUT_MS",
        "BASH_MAX_TIMEOUT_MS",
        "BASH_MAX_OUTPUT_LENGTH",
        "MAX_MCP_OUTPUT_TOKENS",
    )
    _env_keep = ("ANTHROPIC_API_KEY",)

    def __init__(self, args: dict[str, object] | None = None, *, vision: bool = False) -> None:
        super().__init__(args, vision=vision)
        raw_home = str(self._args.get("claude_home") or "~/.regact/claude-home")
        self._home_root = os.path.realpath(os.path.expanduser(raw_home))
        self._session_home: str | None = None  # this task's fresh config dir (created on demand)
        self._restore_conversation: str | None = None  # a saved conversation for the new home
        self._usage: dict[str, Any] | None = None
        self._tmp_dir: str | None = None  # macOS: this task's CLAUDE_CODE_TMPDIR

    def _real_creds(self) -> str:
        return os.path.join(os.path.expanduser("~"), ".claude", ".credentials.json")

    def _can_isolate(self) -> bool:
        """Relocate to an isolated dir only when auth survives it: a copyable ``.credentials.json``
        exists (file-based login) or the caller forced a home. Else Keychain-only macOS auth, which
        is keyed to the DEFAULT dir, would be lost and the CLI would strand as "Not logged in"."""
        forced = self._args.get("claude_home") is not None
        return (
            forced
            or self._run_token() is not None
            or os.path.exists(os.path.join(self._home_root, ".credentials.json"))
            or os.path.exists(self._real_creds())
        )

    def _run_token(self) -> str | None:
        """A long-lived token for runs, made once with ``claude setup-token``: the variable
        REGACT_CLAUDE_OAUTH_TOKEN, else the file ``oauth_token`` in the isolated root, else a
        CLAUDE_CODE_OAUTH_TOKEN already in the launch environment.

        With one, a task's home holds no copy of the login and nothing here touches the user's
        credential files: the CLI authenticates from the token, which is never refreshed, so a
        run cannot race the user's own sessions for a refresh."""
        token = os.environ.get(_RUN_TOKEN_ENV, "").strip()
        if not token:
            with contextlib.suppress(OSError), open(
                os.path.join(self._home_root, _RUN_TOKEN_FILE), encoding="utf-8"
            ) as handle:
                token = handle.read().strip()
        return token or os.environ.get(_CLI_TOKEN_ENV, "").strip() or None

    def _share_credentials(self) -> None:
        """Keep one token lineage across the real ``~/.claude``, the isolated root and this task's
        home: the credential that expires last is copied over the older ones, never the reverse.

        OAuth rotates the refresh token on every refresh, so the copies diverge the moment one
        process refreshes: whoever holds an older copy is then 'revoked'. A task that lost that
        race gets the live credential before its next turn; a task that won it hands its
        credential to the others, the user's own login included, which would otherwise be the
        revoked one."""
        if self._run_token() is not None:
            return
        paths = [self._real_creds(), os.path.join(self._home_root, ".credentials.json")]
        if self._session_home is not None:
            paths.append(os.path.join(self._session_home, ".credentials.json"))
        age = {path: _credential_age(path) for path in paths}
        live = max(paths, key=lambda path: age[path])
        if age[live] is _MISSING:
            return
        for path in paths:
            if age[path] < age[live] and os.path.isdir(os.path.dirname(path)):
                _replace_file(live, path)

    def _make_session_home(self) -> str:
        """A FRESH per-task config dir seeded with ONLY the (freshest) auth credential - no
        projects/memory, sessions, or history from any prior task or run (which a shared home would
        accumulate). The root persists the login; each task gets its own empty dir under it."""
        sessions = os.path.join(self._home_root, "session")
        home = os.path.join(sessions, uuid.uuid4().hex)
        os.makedirs(home, exist_ok=True)
        for name in os.listdir(sessions):  # homes kept for a resume that never came
            kept = os.path.join(sessions, name)
            if time.time() - os.path.getmtime(kept) > _KEPT_HOME_MAX_AGE_S:
                shutil.rmtree(kept, ignore_errors=True)
        self._session_home = home
        self._share_credentials()
        if self._restore_conversation is not None:
            shutil.copytree(self._restore_conversation, os.path.join(home, "projects"))
        return home

    def _config_dir(self) -> str:
        """The config dir claude will actually use — decided independently of start(), and cached so
        host_rw_paths()/auth_check()/_configure_home() all agree. A fresh per-task home when we can
        isolate without losing auth; else the real ``~/.claude`` (Keychain-only macOS auth)."""
        if not self._can_isolate():
            return os.path.join(os.path.expanduser("~"), ".claude")
        if self._session_home is None:
            self._session_home = self._make_session_home()
        return self._session_home

    def _configure_workdir(self) -> None:
        # Native confinement: a .claude/settings.json deny-list keeps Claude's file
        # tools inside the workdir (it cannot read the game data outside it).
        settings_dir = os.path.join(self._cwd, ".claude")
        os.makedirs(settings_dir, exist_ok=True)
        settings = claude_deny_settings(self._cwd, deny_images=not self._vision)
        settings["autoMemoryEnabled"] = False
        settings["hooks"] = {
            "PostToolUse": [{"matcher": "*", "hooks": [{"type": "command", "command": _NOTE_HOOK}]}]
        }
        with open(os.path.join(settings_dir, "settings.json"), "w", encoding="utf-8") as handle:
            json.dump(settings, handle, indent=2)
        self._configure_home()
        self._env_overrides["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
        if sys.platform == "darwin":
            self._env_overrides["CLAUDE_CODE_TMPDIR"] = self._private_tmp()
        if self._base_url:  # an Anthropic-compatible server, e.g. llama.cpp's llama-server
            self._env_overrides |= {
                "ANTHROPIC_BASE_URL": self._base_url,
                "ANTHROPIC_AUTH_TOKEN": self._api_key or "local",
                "ANTHROPIC_API_KEY": "",
                "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            }
            if self._args.get("context_window"):
                window = str(int(self._args["context_window"]))  # sizes its compaction
                self._env_overrides["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = window
        if self._args.get("max_output_tokens"):
            cap = str(int(self._args["max_output_tokens"]))
            self._env_overrides["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = cap
        budget = self._args.get("max_thinking_tokens")
        if budget:
            self._env_overrides["MAX_THINKING_TOKENS"] = str(budget)
        timeout = self._args.get("bash_timeout_ms")
        if timeout:  # the Bash timeout when the model passes none; its own cap must not undercut it
            ms = int(timeout)
            self._env_overrides["BASH_DEFAULT_TIMEOUT_MS"] = str(ms)
            self._env_overrides["BASH_MAX_TIMEOUT_MS"] = str(max(ms, _CLAUDE_BASH_MAX_TIMEOUT_MS))

    def _configure_home(self) -> None:
        """Point claude at its config dir. When we isolate, that dir is a fresh per-task home seeded
        with only auth (see :meth:`_make_session_home`), so no prior session's memory / transcript /
        history leaks in. On Keychain-only auth we leave ``CLAUDE_CONFIG_DIR`` unset so claude keeps
        its real home + auth."""
        config_dir = self._config_dir()
        if (token := self._run_token()) is not None and not self._base_url:
            self._env_overrides[_CLI_TOKEN_ENV] = token  # never sent to a self-hosted server
        if config_dir == os.path.join(os.path.expanduser("~"), ".claude"):
            return  # Keychain-only auth: real home, relocating would drop auth
        self._env_overrides["CLAUDE_CONFIG_DIR"] = config_dir

    async def close(self) -> None:
        """Drop the per-task config home on teardown, so seeded auth + session state do not
        accumulate - unless the task may be resumed (``keep_session``). Its conversation is first
        copied to logs/claude_projects, which continues it once the home is gone (a later extension,
        see config.extend). A token this task refreshed is first handed to the other credential
        files (see _share_credentials).
        """
        await super().close()
        if self._tmp_dir is not None:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None
        if self._session_home is None:
            return
        self._share_credentials()
        self._usage = claude_usage(self._session_home)  # before the home and its logs are deleted
        projects = os.path.join(self._session_home, "projects")
        if (saved := self._saved_conversation()) is not None and os.path.isdir(projects):
            with contextlib.suppress(OSError):  # best-effort: the home itself may still be kept
                shutil.copytree(projects, saved, dirs_exist_ok=True)
        if not self.keep_session:
            shutil.rmtree(self._session_home, ignore_errors=True)
        self._session_home = None

    def deliver_after_tool(self, message: str) -> bool:
        """The PostToolUse hook in the workdir settings hands this file's content to the model
        as additional context after its current tool, then removes it."""
        path = os.path.join(self._config_dir(), _NOTE_FILE)
        try:
            with open(path, encoding="utf-8") as handle:
                waiting = json.load(handle)["hookSpecificOutput"]["additionalContext"] + "\n\n"
        except (OSError, ValueError, KeyError):
            waiting = ""
        note = {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": waiting + message,
            }
        }
        temporary = f"{path}.{uuid.uuid4().hex}.tmp"
        try:
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump(note, handle)
            os.replace(temporary, path)
        except OSError:
            return False
        return True

    def _saved_conversation(self) -> str | None:
        if not self._cwd:
            return None
        run_dir = os.path.dirname(os.path.abspath(self._cwd))
        return os.path.join(run_dir, "logs", _SAVED_CONVERSATION)

    def resume_token(self) -> dict[str, Any] | None:
        if self._session_id is None:
            return None
        return {
            "session_id": self._session_id,
            "home": self._session_home,
            "saved": self._saved_conversation(),
        }

    def resume_from(self, token: dict[str, Any]) -> None:
        home, saved = token.get("home"), token.get("saved")
        if home is not None and os.path.isdir(home):
            self._session_home = home
            self._share_credentials()
        elif home is not None:
            if saved is None or not os.path.isdir(saved):
                raise RuntimeError(f"the conversation's Claude home is gone: {home}")
            self._restore_conversation = saved  # into the new home, see _make_session_home
        self._session_id = token["session_id"]

    def usage_limit_reset(self, message: str) -> float | None:
        return limit_reset_unix(message, time.time())

    def usage(self) -> dict[str, Any] | None:
        return self._usage

    def prompt_for_transcript(self, prepared: str) -> str:
        return "[Claude Code system prompt — supplied by Claude Code, not captured]\n\n" + prepared

    def capabilities(self) -> Capabilities:
        return Capabilities(
            system_prompt="append",  # --append-system-prompt
            tool_protocol="client_cli",  # native bash/file tools; submit/exit via the workdir CLI
            permission_hooks=True,  # .claude/settings.json deny-list + permission mode
            streams_tool_calls=True,
            supports_inject=False,  # per-turn resume; injection is prepended next turn
            writes_native_transcript=True,  # .claude session dir
        )

    def launch_probe_argv(self) -> list[str]:
        """Cheap liveness check: the Claude CLI must be executable inside the sandbox."""
        return ["claude", "--version"]

    def auth_check(self) -> tuple[str, str] | None:
        """Detect the "Not logged in" case without spending a real turn.

        ``claude -p`` with a trivial prompt errors immediately with an auth message when
        unauthenticated (or when the config dir was relocated away from Keychain auth),
        so we can catch it cheaply. Uses the same ``CLAUDE_CONFIG_DIR`` a real run would.
        """
        if shutil.which("claude") is None:
            return "warn", "'claude' not on PATH"
        env = self._launch_env()
        config_dir = self._config_dir()
        if (token := self._run_token()) is not None:
            env[_CLI_TOKEN_ENV] = token
        if config_dir != os.path.join(os.path.expanduser("~"), ".claude"):
            env["CLAUDE_CONFIG_DIR"] = config_dir
        try:
            proc = subprocess.run(
                ["claude", "-p", "hi", "--output-format", "json"],
                capture_output=True,
                text=True,
                timeout=60,
                env=env,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return "warn", f"could not run auth check ({type(exc).__name__})"
        out = (proc.stdout or "") + (proc.stderr or "")
        if "Not logged in" in out or "authentication_failed" in out or "Please run /login" in out:
            return "warn", "not logged in — run `claude` once to authenticate"
        if proc.returncode != 0 and "rate" in out.lower():
            return "warn", "authenticated but rate-limited (out of credits / 5h window)"
        return "ok", "authenticated"

    def host_read_paths(self) -> list[str]:
        home = os.path.expanduser("~")
        paths = [
            *executable_paths("claude"),  # the CLI's bin dir + its real install tree
            os.path.join(home, ".npm"),  # package cache (npm installs); no session data
        ]
        if sys.platform == "darwin" and self._run_token() is None:  # its login is in the Keychain
            paths += [os.path.join(home, "Library/Keychains"), "/Library/Keychains"]
        return paths

    def host_rw_paths(self) -> list[str]:
        home = os.path.expanduser("~")
        config_dir = self._config_dir()  # the dir claude writes to (isolated or real ~/.claude)
        os.makedirs(config_dir, exist_ok=True)  # must exist for a bind/subpath rule
        paths = [config_dir]
        state = os.path.join(home, ".claude.json")
        if not self._can_isolate() and os.path.exists(state):
            # The real home's state file (the account, every project path): claude on the real home
            # will not start a session without it. An isolated home holds its own.
            paths.append(state)
        if sys.platform == "darwin":  # its temp root and its log cache
            log_cache = os.path.join(home, _MAC_LOG_CACHE)
            os.makedirs(log_cache, exist_ok=True)
            paths += [self._private_tmp(), log_cache]
        return paths

    def _private_tmp(self) -> str:
        """This task's CLI temp root on macOS. The default, /tmp/claude-<uid>, is shared with the
        user's other Claude Code sessions and holds their scratch files and command outputs. Short,
        because the CLI binds Unix sockets under it."""
        if self._tmp_dir is None:
            self._tmp_dir = os.path.realpath(tempfile.mkdtemp(prefix="cc-", dir="/tmp"))
        return self._tmp_dir

    def host_egress_hosts(self) -> list[str]:
        return self._egress_hosts(["api.anthropic.com"])  # not statsig / sentry telemetry

    def _command(self, message: str) -> tuple[list[str], str | None]:
        if self._session_home is not None:  # every turn starts from the live credential
            self._share_credentials()
        argv = ["claude", "-p", message, "--output-format", "stream-json", "--verbose"]
        argv += ["--permission-mode", str(self._args.get("permission_mode", "bypassPermissions"))]
        if self._args.get("effort"):
            argv += ["--effort", str(self._args["effort"])]
        if self._session_id is not None:
            argv += ["--resume", self._session_id]
        elif self._system_prompt:
            argv += ["--append-system-prompt", self._system_prompt]
        if self._model:
            argv += ["--model", self._model]
        tools: Any = self._args.get("tools") or _CLAUDE_TOOLS
        argv += ["--tools", tools if isinstance(tools, str) else ",".join(tools)]
        return argv, None  # message is passed as the -p argument, not stdin

    def _track_session(self, obj: dict[str, Any]) -> None:
        session_id = obj.get("session_id")
        if isinstance(session_id, str):
            self._session_id = session_id

    def _parse_events(self, obj: dict[str, Any]) -> list[AgentEvent]:
        kind = obj.get("type")
        if kind == "assistant":
            return _blocks_to_events(_content(obj))
        if kind == "user":
            return [
                ToolResult(
                    id=str(block.get("tool_use_id", "")),
                    output=_text_of(block.get("content")),
                    is_error=bool(block.get("is_error", False)),
                    images=tool_result_images(block.get("content")),
                )
                for block in _content(obj)
                if block.get("type") == "tool_result"
            ]
        if kind == "result":
            if obj.get("is_error") or obj.get("subtype") not in (None, "success"):
                return [AgentError(ErrorCategory.AGENT_API, _text_of(obj.get("result")))]
            usage = obj.get("usage")
            return [
                IterationComplete(
                    final_text=_text_of(obj.get("result")),
                    usage=usage if isinstance(usage, dict) else None,
                )
            ]
        return []  # "system"/init and anything else: tracked or ignored


def _content(obj: dict[str, Any]) -> list[dict[str, Any]]:
    message = obj.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def _blocks_to_events(blocks: list[dict[str, Any]]) -> list[AgentEvent]:
    events: list[AgentEvent] = []
    for block in blocks:
        btype = block.get("type")
        if btype == "text":
            events.append(TextDelta(_text_of(block.get("text"))))
        elif btype == "thinking":
            text = _text_of(block.get("thinking"))
            if text:
                events.append(ThinkingDelta(text))
        elif btype == "tool_use":
            tool_input = block.get("input")
            events.append(
                ToolCall(
                    id=str(block.get("id", "")),
                    name=str(block.get("name", "")),
                    input=tool_input if isinstance(tool_input, dict) else {},
                )
            )
    return events


def _text_of(value: Any) -> str:
    """Claude content can be a string or a list of text blocks; flatten to text."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(b.get("text", "") for b in value if isinstance(b, dict))
    return "" if value is None else str(value)
