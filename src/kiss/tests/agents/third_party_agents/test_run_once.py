# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for ChannelRunner.run_once() — no mocks or test doubles.

Tests the one-shot poll mode: run_once(), _has_bot_reply(), and the CLI
integration for ``--channel``.  Every Slack call goes through the real
``SlackChannelBackend`` to a local Web API emulator selected with the
supported ``KISS_SLACK_BASE_URL`` setting.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.third_party_agents import _kiss_web_launcher
from kiss.agents.third_party_agents._channel_agent_utils import ChannelRunner
from kiss.agents.third_party_agents.irc.irc_sea import IRCChannelBackend
from kiss.agents.third_party_agents.slack.slack_sea import (
    SlackChannelBackend,
    _save_token,
    main,
)
from kiss.tests.agents.third_party_agents.recording_daemon import serve_recording_daemon
from kiss.tests.agents.third_party_agents.recording_http import RecordingServer, recording_server
from kiss.tests.agents.third_party_agents.slack_invalid_auth import (
    InvalidAuthHandler,
    slack_method,
)

BOT_USER_ID = "U_BOT"
PARENT_TS = "1234.5678"


class _SlackThreadApiHandler(InvalidAuthHandler):
    """Local Slack Web API: ``auth.test`` succeeds, ``conversations.replies`` is scripted.

    ``replies`` is the JSON body returned for ``conversations.replies``;
    every other method answers ``invalid_auth`` like the parent.
    """

    replies: dict[str, Any] = {}

    def _respond(self) -> None:
        method = slack_method(self.path)
        if method not in ("auth.test", "conversations.replies"):
            super()._respond()
            return
        self.record_request(None)
        self._read_raw()
        if method == "auth.test":
            body: dict[str, Any] = {"ok": True, "user_id": BOT_USER_ID, "user": "bot", "team": "T1"}
        else:
            body = type(self).replies
        self._json(200, body)


@contextmanager
def _connected_slack_runner(
    monkeypatch: pytest.MonkeyPatch, replies: dict[str, Any]
) -> Iterator[tuple[ChannelRunner, RecordingServer]]:
    """Yield a ChannelRunner over a real, connected SlackChannelBackend.

    The backend talks to a loopback emulator whose
    ``conversations.replies`` answer is *replies*.
    """
    handler = type("_Handler", (_SlackThreadApiHandler,), {"replies": replies})
    with recording_server(handler) as server:
        monkeypatch.setenv("KISS_SLACK_BASE_URL", server.base_url)
        _save_token("xoxb-thread-test")
        backend = SlackChannelBackend()
        assert backend.connect() is True, backend.connection_info
        yield ChannelRunner(backend=backend, channel_name="test", agent_name="test"), server


def _replies_paths(server: RecordingServer) -> list[str]:
    """Return the recorded request paths other than the connect-time ``auth.test``."""
    return [r["path"] for r in server.requests if r["path"] != "/api/auth.test"]


class TestRunOnceConnectFailure:
    """Tests for run_once() when backend connection fails."""

    def test_run_once_raises_on_connect_failure(self) -> None:
        """run_once() raises RuntimeError when backend.connect() returns False."""
        backend = SlackChannelBackend()
        poller = ChannelRunner(
            backend=backend,
            channel_name="test-channel",
            agent_name="test",
        )
        with pytest.raises(RuntimeError, match="Failed to connect"):
            poller.run_once()


class TestHasBotReply:
    """Tests for ChannelRunner._has_bot_reply() through the real Slack backend."""

    def test_backend_without_thread_polling_returns_false(self) -> None:
        """_has_bot_reply returns False when the backend has no poll_thread_messages.

        ``IRCChannelBackend`` is a real backend without thread support,
        so the runner's ``_poll_thread_fn`` is ``None``.
        """
        poller = ChannelRunner(backend=IRCChannelBackend(), channel_name="test", agent_name="test")
        assert poller._poll_thread_fn is None
        msg = {"ts": PARENT_TS, "reply_count": 5, "user": "U_HUMAN"}
        assert poller._has_bot_reply("C_TEST", msg) is False

    def test_zero_reply_count_does_not_poll(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """_has_bot_reply returns False without a Slack call when the message has no replies."""
        with _connected_slack_runner(monkeypatch, {"ok": True, "messages": []}) as (poller, server):
            msg = {"ts": PARENT_TS, "reply_count": 0, "user": "U_HUMAN"}
            assert poller._has_bot_reply("C_TEST", msg) is False
            assert _replies_paths(server) == []

    def test_no_ts_does_not_poll(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """_has_bot_reply returns False without a Slack call when the message has no ts."""
        with _connected_slack_runner(monkeypatch, {"ok": True, "messages": []}) as (poller, server):
            msg = {"reply_count": 3, "user": "U_HUMAN"}
            assert poller._has_bot_reply("C_TEST", msg) is False
            assert _replies_paths(server) == []

    def test_no_bot_reply_in_thread(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """_has_bot_reply returns False when only humans and another bot replied."""
        replies = {
            "ok": True,
            "messages": [
                {"user": "U_HUMAN", "ts": PARENT_TS, "text": "parent"},
                {"user": "U_OTHER_HUMAN", "ts": "1234.6000", "text": "ok"},
                {"bot_id": "B_SUPPORT", "user": "U_SUPPORT", "ts": "1234.6500", "text": "hi"},
            ],
        }
        with _connected_slack_runner(monkeypatch, replies) as (poller, server):
            msg = {"ts": PARENT_TS, "reply_count": 1, "user": "U_HUMAN"}
            assert poller._has_bot_reply("C_TEST", msg) is False
            assert _replies_paths(server) == ["/api/conversations.replies"]

    def test_bot_reply_in_thread(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """_has_bot_reply returns True when the signed-in bot user posted in the thread."""
        replies = {
            "ok": True,
            "messages": [
                {"user": "U_HUMAN", "ts": PARENT_TS, "text": "parent"},
                {"user": BOT_USER_ID, "ts": "1234.7000", "text": "done"},
            ],
        }
        with _connected_slack_runner(monkeypatch, replies) as (poller, server):
            msg = {"ts": PARENT_TS, "reply_count": 1, "user": "U_HUMAN"}
            assert poller._has_bot_reply("C_TEST", msg) is True
            assert _replies_paths(server) == ["/api/conversations.replies"]

    def test_slack_error_returns_false(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """_has_bot_reply returns False when Slack answers conversations.replies with an error."""
        replies = {"ok": False, "error": "thread_not_found"}
        with _connected_slack_runner(monkeypatch, replies) as (poller, server):
            msg = {"ts": PARENT_TS, "reply_count": 1, "user": "U_HUMAN"}
            assert poller._has_bot_reply("C_TEST", msg) is False
            assert _replies_paths(server) == ["/api/conversations.replies"]


class TestCLIOneShotMode:
    """Tests for CLI integration of one-shot poll mode."""

    def test_channel_without_token_exits(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--channel without token exits when no token stored.

        The _make_backend factory calls sys.exit(1) when no token
        is found, before run_once() is reached.
        """
        monkeypatch.setattr(
            sys, "argv", ["kiss-slack", "--channel", "test-channel", "-m", "test-model"]
        )
        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 1
        out = capsys.readouterr().out
        assert "Not authenticated" in out

    def test_channel_with_invalid_token(
        self,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        invalid_auth_server: RecordingServer,
    ) -> None:
        """One-shot mode with invalid token prints checking message and raises.

        When a token exists but is invalid, _make_backend succeeds
        (it only loads the token), but run_once() fails at connect().
        The Web API is a local server answering ``invalid_auth`` exactly
        like slack.com does for a bad token, selected through the
        supported ``KISS_SLACK_BASE_URL`` setting, so the test is
        deterministic offline.
        """
        _save_token("xoxb-invalid-for-oneshot-test")
        invalid_auth_server.requests.clear()
        monkeypatch.setenv("KISS_SLACK_BASE_URL", invalid_auth_server.base_url)
        monkeypatch.setattr(
            sys, "argv", ["kiss-slack", "--channel", "some-channel", "-m", "test-model"]
        )
        with pytest.raises(RuntimeError, match="Failed to connect"):
            main()
        assert [r["path"] for r in invalid_auth_server.requests] == ["/api/auth.test"]
        out = capsys.readouterr().out
        assert "Checking Slack channel for pending messages..." in out


CHANNEL_ID = "C0AKYSNLB7W"
_OWN = {"bot_id": "B_LOOP", "ts": "100.1", "text": "loop answer"}
_SUPPORT = {"bot_id": "B_SUPPORT", "user": "U_SUPPORT", "ts": "100.2", "text": "ticket 42"}
_OTHER = {"bot_id": "B_OTHER", "user": "U_OTHER_BOT", "ts": "100.3", "text": "deploy done"}
_HUMAN = {"user": "U_HUMAN", "ts": "100.4", "text": "human question"}
_HOOK = {"subtype": "bot_message", "bot_id": "B_HOOK", "ts": "100.6", "text": "ticket 43"}


class _SlackChannelApiHandler(InvalidAuthHandler):
    """Local Slack Web API for a full tick: a bot-token ``auth.test`` and a scripted history."""

    history: list[dict[str, Any]] = []

    def _respond(self) -> None:
        method = slack_method(self.path)
        self.record_request(None)
        self._read_raw()
        bodies: dict[str, dict[str, Any]] = {
            "auth.test": {"ok": True, "user_id": "U_LOOP", "bot_id": "B_LOOP", "user": "loop"},
            "conversations.info": {"ok": True, "channel": {"id": CHANNEL_ID}},
            "conversations.history": {"ok": True, "messages": type(self).history},
            "conversations.replies": {"ok": True, "messages": []},
            "chat.postMessage": {"ok": True, "ts": "200.1"},
        }
        self._json(200, bodies.get(method, {"ok": True}))


def _tick(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    history: list[dict[str, Any]],
    allow_users: list[str] | None,
) -> tuple[int, list[str], RecordingServer]:
    """Run one real ``run_once`` tick over *history*; return processed count, prompts, server."""
    handler = type("_Handler", (_SlackChannelApiHandler,), {"history": history})
    with (
        recording_server(handler) as server,
        serve_recording_daemon(
            _kiss_web_launcher, "_ENDPOINT_FILE_OVERRIDE", text="handled", chat_id="chat-1"
        ) as daemon,
    ):
        monkeypatch.setenv("KISS_SLACK_BASE_URL", server.base_url)
        _save_token("xoxb-tick-test")
        runner = ChannelRunner(
            backend=SlackChannelBackend(),
            channel_name=CHANNEL_ID,
            agent_name="Slack Background Agent",
            sea_path="",
            model_name="test-model",
            max_budget=1.0,
            work_dir=str(tmp_path),
            allow_users=allow_users,
            state_path=tmp_path / "state.json",
        )
        processed = runner.run_once()
        return processed, daemon.launched_prompts, server


class TestOtherBots:
    """Messages of other bots are ignored unless the bot is in ``--allow-users``."""

    def test_other_bots_ignored_by_default(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Only the human message runs a task; own and other bots' messages are skipped."""
        processed, prompts, server = _tick(
            monkeypatch, tmp_path, [_OWN, _SUPPORT, _OTHER, _HUMAN], None
        )
        assert processed == 1
        assert len(prompts) == 1 and "human question" in prompts[0]
        assert server.paths().count("/api/chat.postMessage") == 1

    def test_allowed_bot_is_answered_without_pairing_others(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """An allowed bot runs a task; another bot gets neither a task nor a pairing reply."""
        processed, prompts, server = _tick(
            monkeypatch, tmp_path, [_OWN, _SUPPORT, _OTHER, _HOOK], ["U_SUPPORT", "B_HOOK"]
        )
        assert processed == 2
        assert len(prompts) == 2
        assert "ticket 42" in prompts[0] and "ticket 43" in prompts[1]
        assert server.paths().count("/api/chat.postMessage") == 2

    def test_thread_followups_from_bots(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A follow-up from an allowed bot is selected; own and other bots' replies are not."""
        with _connected_slack_runner(monkeypatch, {"ok": True, "messages": []}) as (poller, _):
            own = {"user": BOT_USER_ID, "ts": "100.5", "text": "loop answer"}
            replies = [own, _SUPPORT, _OTHER]
            poller._allow_users = {"U_SUPPORT"}
            assert poller._select_thread_followups(replies, PARENT_TS, "0") == [_SUPPORT]
            poller._allow_users = None
            assert poller._select_thread_followups(replies, PARENT_TS, "0") == []
