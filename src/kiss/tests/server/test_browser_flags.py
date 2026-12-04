# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a chat's own Chromium switches (``set_browser_flags``) and the Chromium they start.

Real ``WebUseTool`` objects, one for each chat and each on a thread of
its own as two tasks are, a real :class:`BrowserTabService` behind a
real :class:`AgentServer`, and real Chromiums.  Two chats map the same
address, ``http://localhost:3000``, to two different local servers with
``--host-resolver-rules``: what each tool and each Browser tab then
shows is the page of its own server.  Whether a chat's Chromium runs is
read from its profile's lock and the process table, never from the tool.

Not reached without a test double: the wait of ``_end_chat_chromium``
for a Chromium of another process that outlives its kill, a Stop that
lands between the start of a Chromium and its entry in the registry
(they are one step, ``_join_chat_chromium``), the installation of
a Chromium that is missing (it is installed where the tests run), the
removal of a chat's switches by another tool in the instant between a
tool's look at them and its start of the Chromium (the start is called
by itself here; a web tool call then launches the built-in browser and
``show_browser`` reports the removal), and
a Browser tab service that does not say within its 5 seconds which
tabs it shows (``tab_mirror.mirrored`` then answers ``None``, which
keeps a Chromium that may be watched).
"""

from __future__ import annotations

import http.server
import os
import signal
import socket
import subprocess
import sys
import threading
import urllib.request
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import tab_mirror, web_stealth
from kiss.agents.sorcar import web_use_tool as wut
from kiss.agents.sorcar.web_use_tool import WebUseTool
from kiss.core.config import kiss_home
from kiss.core.processes import pid_alive
from kiss.server.browser_tab import BrowserTabService
from kiss.server.server import AgentServer
from kiss.tests.server.test_browser_mirror import _closed, _opened, _tabs_shown, _UserChrome
from kiss.tests.server.test_browser_tab_service import ConnPrinter, _events, _Viewer, _wait

pytestmark = [
    pytest.mark.timeout(300),
    pytest.mark.skipif(sys.platform == "win32", reason="the profile lock names no pid on Windows"),
]


class _Named(http.server.BaseHTTPRequestHandler):
    """Every page is titled and headed with the name of its server."""

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        name = self.server.name  # type: ignore[attr-defined]
        body = f"<title>{name}</title><h1>{name}</h1>".encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - http.server API
        return


@pytest.fixture
def envs() -> Iterator[dict[str, str]]:
    """Two local servers, "env A" and "env B": the switch that maps localhost:3000 to each."""
    servers = []
    rules = {}
    for name in ("env A", "env B"):
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Named)
        httpd.name = name  # type: ignore[attr-defined]
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
        port = httpd.server_address[1]
        rules[name] = f"--host-resolver-rules=MAP localhost:3000 127.0.0.1:{port}"
    yield rules
    for httpd in servers:
        httpd.shutdown()
        httpd.server_close()


@pytest.fixture
def daemon(tmp_path: Path) -> Iterator[tuple[AgentServer, ConnPrinter]]:
    """A daemon whose Browser tab service is the one the tools mirror into."""
    printer = ConnPrinter()
    server = AgentServer(printer)
    server.browser_tabs = BrowserTabService(printer, tmp_path / "profile")
    tab_mirror.set_mirrors(server.browser_tabs)
    yield server, printer
    server.browser_tabs.shutdown()
    tab_mirror.unset_mirrors(server.browser_tabs)
    web_stealth.stop_virtual_display()


class _Chat:
    """A chat's browser tool on a thread of its own, as each task has one."""

    def __init__(self, chat_id: str) -> None:
        self.chat_id = chat_id
        self._thread = ThreadPoolExecutor(1)
        self.tool: WebUseTool = self._thread.submit(WebUseTool, chat_id=chat_id).result()

    def __getattr__(self, name: str) -> Callable[..., Any]:
        return lambda *args: self._thread.submit(getattr(self.tool, name), *args).result(120)

    def chromium_pid(self) -> int | None:
        """The pid of the chat's own Chromium, as its profile's lock names it, if it runs."""
        pid = wut._read_lock_pid(str(kiss_home() / "browser_flags" / self.chat_id / "profile"))
        return pid if pid is not None and pid_alive(pid) else None


@pytest.fixture
def chats() -> Iterator[Callable[[], _Chat]]:
    """Makes chats with ids of their own; every tool is closed and no Chromium left behind."""
    made: list[_Chat] = []

    def chat(chat_id: str | None = None) -> _Chat:
        made.append(_Chat(f"flags-{uuid.uuid4().hex[:12]}" if chat_id is None else chat_id))
        return made[-1]

    yield chat
    for one in made:
        one.close_browser()
        one.close()
        assert one.chromium_pid() is None


def _shown_page(server: AgentServer, printer: ConnPrinter, tab_id: str, conn: str) -> str:
    """The title a surface that shows *tab_id* is told, once it has a picture of the page."""
    viewer = _Viewer(server, printer, tab_id, conn)
    viewer.show(500, 400)
    _wait(viewer.frames, f"a picture of {tab_id}", 60)
    state: list[dict[str, Any]] = _wait(
        lambda: _events(printer, "browserState", tab_id=tab_id), f"the state of {tab_id}"
    )
    viewer.hide()
    return str(state[-1]["title"])


def test_two_chats_browse_and_show_one_address_each_in_its_own_chromium(
    daemon: tuple[AgentServer, ConnPrinter], chats: Callable[..., _Chat], envs: dict[str, str]
) -> None:
    """Each chat's switches reach its own Chromium, hidden or in a Browser tab, across its tasks.

    Hidden, a chat's Chromium is announced nowhere and ends with the
    task.  Shown, each chat has a Browser tab named for it that streams
    its own page, the tab and the Chromium stay when the task ends, and
    the chat's next task finds both as they were.
    """
    server, printer = daemon
    a, b = chats(), chats()
    assert "--host-resolver-rules=MAP localhost:3000" in a.set_browser_flags(envs["env A"])
    assert envs["env B"] in b.set_browser_flags(f"\n {envs['env B']} \n")
    assert a.set_browser_flags(envs["env A"]) == "The browser flags are unchanged."
    assert a.go_to_url("http://localhost:3000/").startswith("Page: env A\n")
    assert b.go_to_url("http://localhost:3000/").startswith("Page: env B\n")
    assert a.chromium_pid() and b.chromium_pid() and a.chromium_pid() != b.chromium_pid()
    assert not a.tool._user_sees_page()
    assert a.show_browser(False) == "Browser is already headless."
    assert not _events(printer, "openBrowserTab")

    assert a.show_browser() == "Browser is now visible in the Browser tab."
    assert b.show_browser() == "Browser is now visible in the Browser tab."
    assert a.show_browser() == "Browser is already visible."
    assert a.tool._user_sees_page()
    tabs = [_opened(printer), _opened(printer, 2)]
    assert [(tab["tab_id"], tab["url"], tab["title"], tab["browser"]) for tab in tabs] == [
        ("browser__1", "http://localhost:3000/", "env A", f"Chromium of chat {a.chat_id[:8]}"),
        ("browser__2", "http://localhost:3000/", "env B", f"Chromium of chat {b.chat_id[:8]}"),
    ]
    assert _shown_page(server, printer, "browser__1", "c1") == "env A"
    assert _shown_page(server, printer, "browser__2", "c2") == "env B"

    # The end of both tasks: A hides its Chromium first, B leaves its shown.
    assert a.show_browser(False) == "Browser is now headless."
    _closed(printer, "browser__1")
    pid_a, pid_b = a.chromium_pid(), b.chromium_pid()
    assert pid_a and pid_b
    a.close()
    b.close()
    assert a.chromium_pid() is None and not pid_alive(pid_a)
    assert b.chromium_pid() == pid_b
    assert not _events(printer, "closeBrowserTab", tab_id="browser__2")

    # B's next task: the same switches, the same Chromium, page and Browser tab.
    later = chats(b.chat_id)
    assert later.tool._chat_flags() == [envs["env B"]]
    assert later.get_page_content().startswith("Page: env B\n")
    assert later.chromium_pid() == pid_b
    assert later.show_browser() == "Browser is already visible."
    # Another task of the chat that shows before it browses joins it as it is, and leaves it.
    again = chats(b.chat_id)
    assert again.show_browser() == "Browser is now visible in the Browser tab."
    again.close()
    assert later.get_page_content().startswith("Page: env B\n") and later.chromium_pid() == pid_b
    assert len(_events(printer, "openBrowserTab")) == 2
    assert later.close_browser().startswith("Browser closed.")
    _closed(printer, "browser__2")
    assert not pid_alive(pid_b)


def test_the_switches_are_checked_replaced_and_removed(
    chats: Callable[..., _Chat], envs: dict[str, str], tmp_path: Path
) -> None:
    """What is no switch of a chat's is refused; other switches start another Chromium."""
    for no_chat in ("", "../elsewhere"):
        refused = chats(no_chat).set_browser_flags(envs["env A"])
        assert refused == "Error setting the browser flags: this browser belongs to no chat."
    chat = chats()
    folder = kiss_home() / "browser_flags" / chat.chat_id
    reserved = ("--user-data-dir=/tmp/x", "--headless", "--remote-debugging-port=9")
    for bad in ("localhost:3000", *reserved):
        assert chat.set_browser_flags(f"--lang=de\n{bad}").startswith(
            f"Error setting the browser flags: {bad!r} is not a switch"
        )
    assert not folder.exists()
    # Without a daemon nothing shows Browser tabs, and nothing is started to show.
    chat.set_browser_flags(envs["env A"])
    assert (folder / "flags").read_text() == envs["env A"] + "\n"
    assert chat.show_browser().startswith("Error making the browser visible: a browser with flags")
    assert chat.chromium_pid() is None
    assert chat.go_to_url("http://localhost:3000/").startswith("Page: env A\n")
    first = chat.chromium_pid()
    assert first
    # A daemon that is shutting down shows nothing either: no tab is reported as shown.
    stopped = BrowserTabService(ConnPrinter(), tmp_path / "profile")
    stopped.shutdown()
    tab_mirror.set_mirrors(stopped)
    try:
        assert chat.show_browser().startswith("Error making the browser visible: no tab of ")
    finally:
        tab_mirror.unset_mirrors(stopped)
    assert not (folder / "shown").exists() and chat.chromium_pid() == first

    chat.set_browser_flags(f"--lang=de\n{envs['env B']}")
    assert not pid_alive(first)
    assert (folder / "flags").read_text() == f"--lang=de\n{envs['env B']}\n"
    assert chat.go_to_url("http://localhost:3000/").startswith("Page: env B\n")
    second = chat.chromium_pid()
    assert second and second != first

    assert chat.set_browser_flags("").startswith("The browser flags are removed")
    assert not pid_alive(second) and not (folder / "flags").exists()
    # The built-in Chromium again: it knows no rule for localhost:3000.
    assert chat.go_to_url("data:text/html,<title>plain</title>").startswith("Page: plain\n")
    assert chat.chromium_pid() is None
    assert not chat.tool._user_sees_page()

    # A tool of the chat that was made before switches were set has them as they are now.
    other = chats(chat.chat_id)
    chat.set_browser_flags(envs["env A"])
    assert other.go_to_url("http://localhost:3000/").startswith("Page: env A\n")
    assert other.set_browser_flags("").startswith("The browser flags are removed")
    assert not (folder / "flags").exists() and other.chromium_pid() is None
    # A start that was under way when the switches were removed starts nothing.
    assert chat._attach_chat_chromium() is False
    assert chat.chromium_pid() is None and not wut._CHAT_CHROMIUM_USERS


def test_a_chromium_that_cannot_be_used_is_reported_and_one_that_died_is_started_again(
    daemon: tuple[AgentServer, ConnPrinter],
    chats: Callable[..., _Chat],
    envs: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No tab to drive, no answer in time, killed behind the tool's back."""
    server, printer = daemon
    chat = chats()
    folder = kiss_home() / "browser_flags" / chat.chat_id
    # A switch that leaves Chromium without a tab: started and ended twice, then reported.
    chat.set_browser_flags("--no-startup-window")
    for answer in (chat.go_to_url("http://localhost:3000/"), chat.show_browser()):
        assert ": Error attaching to Chrome at http://127.0.0.1:" in answer
        assert answer.endswith("no open tabs found")
    assert chat.chromium_pid() is None

    # One that has not said where it listens when the wait is over runs on, and is used next.
    chat.set_browser_flags(envs["env A"])
    monkeypatch.setattr(wut, "_CHAT_CHROMIUM_START_SECS", 0)
    assert "The chat's Chromium did not start" in chat.go_to_url("http://localhost:3000/")
    # Asked to be shown, it is not marked as shown when showing it fails.
    assert "The chat's Chromium did not start" in chat.show_browser()
    assert not (folder / "shown").exists()
    monkeypatch.undo()
    assert chat.go_to_url("http://localhost:3000/").startswith("Page: env A\n")
    pid = chat.chromium_pid()
    assert pid
    assert chat.show_browser() == "Browser is now visible in the Browser tab."
    tab = _opened(printer)["tab_id"]

    os.kill(pid, signal.SIGKILL)
    # Reaped without a tool call: one that is shown has no tool left to do it.  Its Browser
    # tab, which nobody was watching, closes with it.
    _wait(lambda: not pid_alive(pid), "the killed Chromium to be reaped")
    assert str(folder / "profile") not in wut._CHAT_CHROMIUMS
    _closed(printer, tab)
    chat.get_page_content()  # the call under which it is found gone may fail, as with any browser
    assert chat.go_to_url("http://localhost:3000/").startswith("Page: env A\n")
    again = chat.chromium_pid()
    assert again not in (None, pid)
    # It was to be shown: the one started in its place is.
    assert _opened(printer, 2)["tab_id"] != tab
    # Without a daemon it cannot be shown, and is not marked as shown any longer.
    tab_mirror.unset_mirrors(server.browser_tabs)
    assert chat.show_browser().startswith("Error making the browser visible: a browser with flags")
    assert not (folder / "shown").exists()
    tab_mirror.set_mirrors(server.browser_tabs)
    # One that is gone when the browser is closed: nothing is left to end.
    os.kill(again, signal.SIGKILL)
    assert chat.close_browser().startswith("Browser closed.")
    assert not pid_alive(again)


_START_AND_LEAVE = """
import os, sys
from kiss.agents.sorcar.web_use_tool import WebUseTool
print(WebUseTool(chat_id=sys.argv[1]).go_to_url("http://localhost:3000/"), flush=True)
os._exit(0)  # as a daemon that is killed: nothing is closed
"""


def test_a_chromium_an_earlier_daemon_process_started_is_found_and_ended(
    chats: Callable[..., _Chat], envs: dict[str, str]
) -> None:
    """The chat's Chromium outlives the process that started it; the next one ends it.

    It is no child of this process, so a tool starts another on its
    profile rather than drive it, and the end of a task that did not
    browse ends it too.  A stranger that was given the pid a crashed
    one left in the profile's lock is not taken for it, not even one
    whose command line starts like the chat's profile argument: neither
    waited for nor ended.
    """
    chat = chats()
    chat.set_browser_flags(envs["env A"])
    left = []
    for _ in range(2):
        earlier = subprocess.run(
            [sys.executable, "-c", _START_AND_LEAVE, chat.chat_id],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert earlier.stdout.startswith("Page: env A\n"), earlier.stderr
        left.append(chat.chromium_pid())
        assert left[-1]
        if len(left) == 1:
            assert chat.get_page_content().split("\n")[1] == "URL: about:blank"
            assert chat.chromium_pid() not in (None, left[0])
        chat.close()
        # Killed, it is no child of this process: whoever inherited it reaps it.
        _wait(lambda: chat.chromium_pid() is None, "the Chromium that was left to be reaped")

    profile = kiss_home() / "browser_flags" / chat.chat_id / "profile"
    lock = profile / "SingletonLock"
    idle = "import time; time.sleep(300)"
    stranger = subprocess.Popen([sys.executable, "-c", idle, f"--user-data-dir={profile} copy"])
    try:
        for ends in (chat.close, chat.close_browser):
            lock.unlink(missing_ok=True)
            lock.symlink_to(f"{socket.gethostname()}-{stranger.pid}")
            assert chat.chromium_pid() == stranger.pid
            assert chat.go_to_url("http://localhost:3000/").startswith("Page: env A\n")
            assert chat.chromium_pid() not in (None, stranger.pid)
            ends()
            lock.unlink(missing_ok=True)
            lock.symlink_to(f"{socket.gethostname()}-{stranger.pid}")
            ends()
            assert stranger.poll() is None
    finally:
        stranger.kill()
        stranger.wait()


def test_the_users_chrome_is_left_running_for_the_chats_chromium_when_that_is_shown(
    daemon: tuple[AgentServer, ConnPrinter],
    chats: Callable[..., _Chat],
    envs: dict[str, str],
    tmp_path: Path,
) -> None:
    """A chat with switches still attaches to the user's Chrome, whose tabs keep their name."""
    _server, printer = daemon
    chrome = _UserChrome(tmp_path / "chrome", "data:text/html,<title>Mine</title>")
    try:
        chat = chats()
        chat.set_browser_flags(envs["env A"])
        assert chat.attach_to_chrome(chrome.url).startswith("Page: Mine\n")
        assert _opened(printer)["browser"] == "Your Chrome"
        assert chat.tool._user_sees_page()
        # Hidden, the tool leaves the user's Chrome too: it is on no browser the user sees.
        assert chat.show_browser(False) == "Browser is now headless."
        _closed(printer, "browser__1")
        assert chat.tool._attached_url is None and not chat.tool._user_sees_page()
        assert chat.attach_to_chrome(chrome.url).startswith("Page: Mine\n")
        assert _opened(printer, 2)["browser"] == "Your Chrome"
        assert chat.show_browser() == "Browser is now visible in the Browser tab."
        _closed(printer, "browser__2")
        assert _opened(printer, 3)["browser"] == f"Chromium of chat {chat.chat_id[:8]}"
        assert chat.go_to_url("http://localhost:3000/").startswith("Page: env A\n")
        with urllib.request.urlopen(chrome.url + "/json/version", timeout=10) as reply:
            assert reply.status == 200
        assert chrome.titles() == ["Mine"]
    finally:
        chrome.stop()


def test_every_tab_is_shown_and_a_chromium_whose_browser_tabs_the_user_closed_is_not(
    daemon: tuple[AgentServer, ConnPrinter], chats: Callable[..., _Chat], envs: dict[str, str]
) -> None:
    """Showing gives each tab of the chat's Chromium a Browser tab, again after they were closed.

    Closed by the user, they open again when the agent asks, and a
    Chromium that has none left when the task ends, ends with it.
    """
    server, printer = daemon
    chat = chats()
    folder = kiss_home() / "browser_flags" / chat.chat_id
    chat.set_browser_flags(envs["env A"])
    assert chat.go_to_url("http://localhost:3000/").startswith("Page: env A\n")
    port = (folder / "profile" / "DevToolsActivePort").read_text().split()[0]
    new_tab = urllib.request.Request(f"http://127.0.0.1:{port}/json/new?about:blank", method="PUT")
    with urllib.request.urlopen(new_tab, timeout=10) as reply:
        assert reply.status == 200
    _wait(  # the tool hears of the tab while it talks to its Chromium
        lambda: chat.get_page_content() and len(chat.tool._context.pages) == 2, "the second tab"
    )

    assert chat.show_browser() == "Browser is now visible in the Browser tab."
    first = _tabs_shown(server, printer)
    assert len(first) == 2
    assert chat.show_browser(False) == "Browser is now headless."
    assert _tabs_shown(server, printer) == []
    assert chat.show_browser() == "Browser is now visible in the Browser tab."
    second = _tabs_shown(server, printer)
    assert len(second) == 2 and not set(first) & set(second)

    # The user closes one: the other is still seen.  The other too: nothing is.
    server._handle_command({"type": "browserClose", "tab_id": second[0]})
    assert _tabs_shown(server, printer) == second[1:]
    assert chat.show_browser() == "Browser is already visible."
    assert chat.tool._user_sees_page()
    server._handle_command({"type": "browserClose", "tab_id": second[1]})
    assert _tabs_shown(server, printer) == []
    assert chat.show_browser() == "Browser is now visible in the Browser tab."
    third = _tabs_shown(server, printer)
    assert len(third) == 2

    for tab_id in third:
        server._handle_command({"type": "browserClose", "tab_id": tab_id})
    assert _tabs_shown(server, printer) == []
    assert not chat.tool._user_sees_page()
    pid = chat.chromium_pid()
    assert pid
    chat.close()
    assert not pid_alive(pid) and not (folder / "shown").exists()


def test_two_tools_of_a_chat_that_start_at_once_have_one_chromium(
    chats: Callable[..., _Chat], envs: dict[str, str]
) -> None:
    """Two tasks of a chat that browse at the same moment start one Chromium.

    Hidden, it is left to the task that goes on when the other ends,
    and ends with the last of the tasks that are on it.
    """
    first = chats()
    first.set_browser_flags(envs["env A"])
    # A tool whose start of it failed is not on it, and keeps no later one running.
    profile = kiss_home() / "browser_flags" / first.chat_id / "profile"
    with pytest.raises(FileNotFoundError):
        chats(first.chat_id).tool._join_chat_chromium(profile, str(profile / "no-chromium"))
    assert not wut._CHAT_CHROMIUM_USERS and not wut._CHAT_CHROMIUMS
    second = chats(first.chat_id)
    with ThreadPoolExecutor(2) as both:
        pages = list(both.map(lambda chat: chat.get_page_content(), (first, second)))
    assert [page.split("\n")[1] for page in pages] == ["URL: about:blank", "URL: about:blank"]
    assert first.tool._chat_cdp_url == second.tool._chat_cdp_url
    assert second.go_to_url("http://localhost:3000/").startswith("Page: env A\n")
    pid = first.chromium_pid()
    assert pid
    first.close()
    assert pid_alive(pid)
    assert second.go_to_url("http://localhost:3000/").startswith("Page: env A\n")
    # One that a third task closes is closed for all; that task is not on the next one.
    third = chats(first.chat_id)
    assert third.get_page_content().startswith("Page: env A\n")
    third.close_browser()
    assert not pid_alive(pid)
    second.get_page_content()  # the call under which it is found gone may fail
    assert second.go_to_url("http://localhost:3000/").startswith("Page: env A\n")
    replacement = second.chromium_pid()
    assert replacement not in (None, pid)
    second.close()
    assert not pid_alive(replacement) and len(wut._CHAT_CHROMIUMS) == 0
