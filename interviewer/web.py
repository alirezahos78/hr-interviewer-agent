"""Local web chat interface: python -m interviewer web.

A single-page chat UI served by the standard library http.server on
127.0.0.1 only. It wraps the same InterviewSession machinery as the CLI
interview: guardrail screening, planner moves, tool calls, and the
coverage board all behave identically, and every web session is saved
under sessions/ (transcript.md, transcript.json, report.md rewritten
after each turn) exactly like a CLI session.

The server assumes one local user. Sessions live in memory keyed by a
random id, each guarded by its own lock so a slow model call cannot
interleave turns; there is no authentication because nothing is exposed
beyond localhost. Replies come from the configured model API only: with
incomplete API configuration the page loads and shows the setup error,
and starting a session is refused rather than simulated.
"""
from __future__ import annotations

import json
import re
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from . import catalog
from .knowledge import build_index
from .provider import ChatProvider, OpenAICompatibleProvider
from .session import InterviewSession
from .settings import Settings, load_settings
from .transcript import SessionRecorder, _citations_in_tool_result

MAX_BODY_BYTES = 64 * 1024
_CITATION_RE = re.compile(r"\[([A-Za-z0-9_./-]+#[A-Za-z0-9_-]+)\]")


class WebError(Exception):
    """An error the API returns as JSON with an HTTP status."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class _WebSession:
    """One browser session: the interview plus its chat history for the UI."""

    def __init__(self, session: InterviewSession):
        self.session = session
        self.lock = threading.Lock()
        self.history: list[dict] = []  # {speaker, text, trace?} for bubbles


class WebApp:
    """Transport-independent core; the HTTP handler is a thin shell."""

    def __init__(self, settings: Settings, out_dir: str | None = None,
                 default_role: str = "ml-engineer",
                 default_candidate: str = "sara-strong",
                 default_mode: str = "structured",
                 provider: ChatProvider | None = None):
        self.settings = settings
        self.out_dir = out_dir
        self.default_role = default_role
        self.default_candidate = default_candidate
        self.default_mode = default_mode
        # Tests inject a double through this seam; production always
        # builds the real API provider. There is no offline mode.
        self._provider = provider
        self.sessions: dict[str, _WebSession] = {}
        self._shared_index = None
        self._sessions_lock = threading.Lock()
        try:
            settings.require_key()
            self.config_error: str | None = None
        except RuntimeError as error:
            self.config_error = str(error)

    # -- catalog -----------------------------------------------------------
    def catalog_payload(self) -> dict:
        roles = []
        for slug in catalog.list_roles():
            role = catalog.load_role(slug)
            roles.append({"slug": slug, "title": role.title, "team": role.team})
        candidates = []
        for slug in catalog.list_candidates():
            candidate = catalog.load_candidate(slug)
            candidates.append({"slug": slug, "name": candidate.name,
                               "headline": candidate.headline})
        return {
            "roles": roles,
            "candidates": candidates,
            "defaults": {"role": self.default_role,
                         "candidate": self.default_candidate,
                         "mode": self.default_mode},
            "model": self.settings.model or None,
            "config_error": self.config_error,
        }

    # -- sessions ----------------------------------------------------------
    def _new_provider(self) -> ChatProvider:
        return self._provider or OpenAICompatibleProvider(self.settings)

    def _index(self):
        # Built once and shared: with embeddings configured this embeds
        # the knowledge chunks a single time (disk-cached after that),
        # not once per web session.
        if self._shared_index is None:
            self._shared_index = build_index(self.settings,
                                             self._new_provider())
        return self._shared_index

    def create_session(self, role: str, candidate: str, mode: str) -> dict:
        if self.config_error:
            raise WebError(503, self.config_error)
        if role not in catalog.list_roles():
            raise WebError(400, f"unknown role '{role}'")
        if candidate not in catalog.list_candidates():
            raise WebError(400, f"unknown candidate '{candidate}'")
        if mode not in ("structured", "baseline"):
            raise WebError(400, f"unknown mode '{mode}'")
        try:
            index = self._index()
        except RuntimeError as error:  # embedding API unreachable etc.
            raise WebError(502, str(error)) from None
        session = InterviewSession(role, candidate, self._new_provider(),
                                   mode=mode, index=index)
        session.attach_recorder(SessionRecorder(
            session, out_dir=self.out_dir, model=self.settings.model,
            base_url=self.settings.base_url, kind="web"))
        entry = _WebSession(session)
        session_id = secrets.token_urlsafe(12)
        with self._sessions_lock:
            self.sessions[session_id] = entry
        # Opening turn, same as the CLI interview command.
        self._take_turn(entry, "Start the interview", show_candidate=False)
        return self.state_payload(session_id)

    def _entry(self, session_id: str) -> _WebSession:
        with self._sessions_lock:
            entry = self.sessions.get(session_id)
        if entry is None:
            raise WebError(404, "unknown session; start a new interview")
        return entry

    def send_message(self, session_id: str, text: str) -> dict:
        text = (text or "").strip()
        if not text:
            raise WebError(400, "message text is empty")
        entry = self._entry(session_id)
        with entry.lock:
            self._take_turn(entry, text, show_candidate=True)
        return self.state_payload(session_id)

    def _take_turn(self, entry: _WebSession, text: str,
                   show_candidate: bool) -> None:
        session = entry.session
        messages_before = len(session.messages)
        try:
            reply = session.turn(text)
        except RuntimeError as error:  # API unreachable, bad key, quota...
            raise WebError(502, str(error)) from None
        trace = self._turn_trace(session, messages_before, reply)
        if show_candidate:
            entry.history.append({"speaker": "candidate", "text": text})
        entry.history.append({"speaker": "interviewer", "text": reply,
                              "trace": trace})

    @staticmethod
    def _turn_trace(session: InterviewSession, messages_before: int,
                    reply: str) -> dict:
        """Tool calls and citations produced by the turn just taken."""
        tools = []
        citations: list[str] = []
        move = session.last_move
        if move is not None:
            citations += [hit.chunk.citation for hit in move.citations]
        for message in session.messages[messages_before:]:
            for call in message.get("tool_calls") or []:
                fn = call.get("function", {})
                tools.append({"name": fn.get("name"),
                              "arguments": fn.get("arguments") or ""})
            if message.get("role") == "tool":
                citations += _citations_in_tool_result(
                    message.get("content") or "")
        citations += _CITATION_RE.findall(reply or "")
        return {
            "move": move.kind if move else None,
            "skill": move.skill if move else None,
            "tools": tools,
            "citations": sorted(set(citations)),
            "validation": list(getattr(session, "last_validation", [])),
            "retriever": session.index.retriever,
        }

    def state_payload(self, session_id: str) -> dict:
        entry = self._entry(session_id)
        session = entry.session
        move = session.last_move
        return {
            "session_id": session_id,
            "role": {"slug": session.role.slug, "title": session.role.title,
                     "team": session.role.team},
            "candidate": {"slug": session.candidate.slug,
                          "name": session.candidate.name,
                          "headline": session.candidate.headline},
            "mode": session.mode,
            "phase": session.planner.phase.value,
            "current_skill": session.planner.current_skill,
            "last_move": ({"kind": move.kind, "skill": move.skill}
                          if move else None),
            "board": session.board.snapshot(),
            "history": entry.history,
            "report": session.report_markdown(),
            "saved_to": (str(session.recorder.folder)
                         if session.recorder else None),
        }


# ---------------------------------------------------------------------------
# HTTP shell
# ---------------------------------------------------------------------------

def make_handler(app: WebApp):
    class Handler(BaseHTTPRequestHandler):
        server_version = "StructuredInterviewer/1.0"

        def log_message(self, *args):  # keep the terminal quiet
            pass

        def _send(self, status: int, body: bytes, content_type: str):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: dict):
            self._send(status, json.dumps(payload, ensure_ascii=False)
                       .encode("utf-8"), "application/json; charset=utf-8")

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                raise WebError(413, "request body too large")
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                raise WebError(400, "request body is not valid JSON") from None
            if not isinstance(data, dict):
                raise WebError(400, "request body must be a JSON object")
            return data

        def do_GET(self):
            path = urlparse(self.path).path
            try:
                if path == "/":
                    self._send(200, PAGE_HTML.encode("utf-8"),
                               "text/html; charset=utf-8")
                elif path == "/api/catalog":
                    self._json(200, app.catalog_payload())
                elif path.startswith("/api/sessions/"):
                    self._json(200, app.state_payload(path.rsplit("/", 1)[1]))
                else:
                    raise WebError(404, "not found")
            except WebError as error:
                self._json(error.status, {"error": error.message})

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                data = self._read_json()
                if path == "/api/sessions":
                    payload = app.create_session(
                        str(data.get("role") or app.default_role),
                        str(data.get("candidate") or app.default_candidate),
                        str(data.get("mode") or app.default_mode))
                    self._json(201, payload)
                elif path.startswith("/api/sessions/") \
                        and path.endswith("/messages"):
                    session_id = path.split("/")[3]
                    self._json(200, app.send_message(
                        session_id, str(data.get("text") or "")))
                else:
                    raise WebError(404, "not found")
            except WebError as error:
                self._json(error.status, {"error": error.message})

    return Handler


def make_server(app: WebApp, port: int) -> ThreadingHTTPServer:
    """Bind localhost only; the UI is for the person running the agent."""
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))


def serve(port: int = 8765, role: str = "ml-engineer",
          candidate: str = "sara-strong", mode: str = "structured",
          out_dir: str | None = None) -> int:
    settings = load_settings()
    app = WebApp(settings, out_dir=out_dir, default_role=role,
                 default_candidate=candidate, default_mode=mode)
    server = make_server(app, port)
    print(f"Web chat interface: http://127.0.0.1:{port}/", flush=True)
    if app.config_error:
        print(f"warning: {app.config_error}", flush=True)
        print("The page will show this error; fix .env and restart.",
              flush=True)
    print("Sessions are saved under sessions/ like CLI interviews. "
          "Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return 0


PAGE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Structured Interviewer</title>
<style>
  :root { color-scheme: light dark; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, "Segoe UI", sans-serif;
         background: #f4f5f7; color: #1c1e21; }
  header { padding: 12px 16px; background: #fff; border-bottom: 1px solid #ddd;
           display: flex; flex-wrap: wrap; gap: 8px; align-items: end; }
  header h1 { font-size: 17px; margin: 0 12px 2px 0; }
  label { font-size: 12px; display: flex; flex-direction: column; gap: 3px; }
  select, button, textarea { font: inherit; font-size: 14px; }
  select { padding: 5px; max-width: 240px; }
  button { padding: 6px 14px; border: 1px solid #bbb; border-radius: 6px;
           background: #fff; cursor: pointer; }
  button.primary { background: #2050c8; border-color: #2050c8; color: #fff; }
  button:disabled { opacity: .5; cursor: wait; }
  #error { display: none; margin: 12px 16px 0; padding: 10px 12px;
           background: #fdecea; border: 1px solid #e5a09c; border-radius: 6px;
           font-size: 14px; white-space: pre-wrap; }
  main { display: flex; gap: 0; align-items: stretch;
         height: calc(100vh - 118px); }
  #chat-pane { flex: 1 1 auto; display: flex; flex-direction: column;
               min-width: 0; }
  #chat { flex: 1; overflow-y: auto; padding: 16px; }
  .bubble { max-width: 78%; padding: 9px 13px; border-radius: 14px;
            margin: 0 0 10px; white-space: pre-wrap; line-height: 1.45;
            font-size: 14.5px; }
  .interviewer { background: #fff; border: 1px solid #ddd;
                 border-bottom-left-radius: 4px; }
  .candidate { background: #2050c8; color: #fff; margin-left: auto;
               border-bottom-right-radius: 4px; }
  .trace { font-size: 12px; color: #555; margin: -6px 0 12px 4px;
           max-width: 78%; }
  .trace code { background: #e8eaf0; padding: 1px 5px; border-radius: 4px; }
  #composer { display: flex; gap: 8px; padding: 12px 16px; background: #fff;
              border-top: 1px solid #ddd; }
  #composer textarea { flex: 1; resize: none; padding: 8px;
                       border: 1px solid #bbb; border-radius: 8px; }
  #side { flex: 0 0 340px; border-left: 1px solid #ddd; background: #fff;
          overflow-y: auto; padding: 14px 16px; font-size: 13.5px; }
  #side h2 { font-size: 14px; margin: 14px 0 8px; }
  #side h2:first-child { margin-top: 0; }
  table { border-collapse: collapse; width: 100%; }
  th, td { text-align: left; padding: 4px 6px; border-bottom: 1px solid #eee;
           vertical-align: top; }
  .state { font-size: 12px; padding: 1px 7px; border-radius: 9px;
           background: #e8eaf0; white-space: nowrap; }
  .covered { background: #d7f0d7; } .notassessed { background: #f6e3c5; }
  .evidence { color: #555; font-size: 12px; }
  #report { white-space: pre-wrap; font-size: 12.5px; background: #f7f7f9;
            border: 1px solid #e2e2e6; border-radius: 6px; padding: 10px;
            display: none; }
  #saved { color: #666; font-size: 12px; word-break: break-all; }
  @media (prefers-color-scheme: dark) {
    body { background: #17181c; color: #e8e8ea; }
    header, #composer, #side, .interviewer { background: #212228;
      border-color: #383a42; }
    button, select, textarea { background: #2a2b33; color: #e8e8ea;
      border-color: #4a4c56; }
    .trace { color: #a8aab3; } .trace code { background: #33343d; }
    th, td { border-color: #33343d; } .state { background: #33343d; }
    .covered { background: #234d23; } .notassessed { background: #5a451d; }
    #report { background: #1d1e24; border-color: #383a42; }
    #error { background: #4a2320; border-color: #7a3a35; }
  }
  @media (max-width: 800px) {
    main { flex-direction: column; height: auto; }
    #chat { min-height: 45vh; } #side { flex: none; border-left: none;
      border-top: 1px solid #ddd; }
  }
</style>
</head>
<body>
<header>
  <h1>Structured Interviewer</h1>
  <label>Role <select id="role"></select></label>
  <label>Candidate <select id="candidate"></select></label>
  <label>Mode
    <select id="mode">
      <option value="structured">structured</option>
      <option value="baseline">baseline</option>
    </select>
  </label>
  <button id="start" class="primary">Start interview</button>
  <button id="new" disabled>New session</button>
</header>
<div id="error"></div>
<main>
  <section id="chat-pane">
    <div id="chat">
      <p style="color:#888">Pick a role and candidate, then start the
      interview. You answer as the candidate; the interviewer asks
      follow-ups based on your answers.</p>
    </div>
    <form id="composer">
      <textarea id="text" rows="2" disabled
        placeholder="Your answer as the candidate... (Enter to send, Shift+Enter for a new line)"></textarea>
      <button id="send" class="primary" disabled>Send</button>
    </form>
  </section>
  <aside id="side">
    <h2>Interview state</h2>
    <div id="meta">No session yet.</div>
    <h2>Coverage board</h2>
    <div id="board">-</div>
    <h2>Report</h2>
    <button id="toggle-report" disabled>Show report</button>
    <pre id="report"></pre>
    <h2>Saved to</h2>
    <div id="saved">-</div>
  </aside>
</main>
<script>
"use strict";
const $ = id => document.getElementById(id);
let sessionId = null, busy = false;

function showError(message) {
  const box = $("error");
  box.textContent = message || "";
  box.style.display = message ? "block" : "none";
}
function setBusy(value) {
  busy = value;
  $("start").disabled = value;
  $("send").disabled = value || !sessionId;
  $("text").disabled = value || !sessionId;
}
async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || ("HTTP " + response.status));
  return data;
}
function fillSelect(select, items, label) {
  select.replaceChildren(...items.map(item => {
    const option = document.createElement("option");
    option.value = item.slug; option.textContent = label(item);
    return option;
  }));
}
async function loadCatalog() {
  const catalog = await api("/api/catalog");
  fillSelect($("role"), catalog.roles, r => r.title + " (" + r.team + ")");
  fillSelect($("candidate"), catalog.candidates,
             c => c.name + " - " + c.headline);
  $("role").value = catalog.defaults.role;
  $("candidate").value = catalog.defaults.candidate;
  $("mode").value = catalog.defaults.mode;
  if (catalog.config_error) {
    showError("API configuration incomplete. " + catalog.config_error);
    $("start").disabled = true;
  }
}
function traceLine(trace) {
  if (!trace) return null;
  const parts = [];
  if (trace.move) parts.push("move: " + trace.move +
    (trace.skill ? " (" + trace.skill + ")" : ""));
  for (const tool of trace.tools || [])
    parts.push("tool: " + tool.name + " " + tool.arguments);
  for (const citation of trace.citations || [])
    parts.push("[" + citation + "]");
  if (trace.retriever && trace.retriever !== "bm25")
    parts.push("retriever: " + trace.retriever);
  for (const event of trace.validation || [])
    parts.push("validation: " + event);
  if (!parts.length) return null;
  const div = document.createElement("div");
  div.className = "trace";
  div.textContent = parts.join("  |  ");
  return div;
}
function render(state) {
  sessionId = state.session_id;
  const chat = $("chat");
  chat.replaceChildren();
  for (const turn of state.history) {
    const bubble = document.createElement("div");
    bubble.className = "bubble " + turn.speaker;
    bubble.dir = "auto";
    bubble.textContent = turn.text;
    chat.appendChild(bubble);
    const trace = traceLine(turn.trace);
    if (trace) chat.appendChild(trace);
  }
  chat.scrollTop = chat.scrollHeight;
  $("meta").textContent =
    state.candidate.name + " for " + state.role.title +
    " | mode: " + state.mode + " | phase: " + state.phase +
    (state.current_skill ? " | current skill: " + state.current_skill : "");
  const table = document.createElement("table");
  const head = document.createElement("tr");
  for (const label of ["Skill", "State", "Score"]) {
    const th = document.createElement("th"); th.textContent = label;
    head.appendChild(th);
  }
  table.appendChild(head);
  for (const row of state.board) {
    const tr = document.createElement("tr");
    const skill = document.createElement("td");
    skill.textContent = row.skill + (row.on_resume ? "" : " (gap)");
    if (row.evidence && row.evidence.length) {
      const ev = document.createElement("div");
      ev.className = "evidence";
      ev.textContent = row.evidence[row.evidence.length - 1];
      skill.appendChild(ev);
    }
    const stateCell = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = "state " + row.state.replace(/ /g, "");
    badge.textContent = row.state;
    stateCell.appendChild(badge);
    const score = document.createElement("td");
    score.textContent = row.score === null ? "-" : row.score + " / 5";
    tr.append(skill, stateCell, score);
    table.appendChild(tr);
  }
  $("board").replaceChildren(table);
  $("report").textContent = state.report;
  $("saved").textContent = state.saved_to || "-";
  $("new").disabled = false;
  $("toggle-report").disabled = false;
  if (state.phase === "wrap-up") $("report").style.display = "block";
  setBusy(false);
}
async function start() {
  if (busy) return;
  setBusy(true); showError("");
  try {
    render(await api("/api/sessions", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({role: $("role").value,
                            candidate: $("candidate").value,
                            mode: $("mode").value}),
    }));
    $("text").focus();
  } catch (error) { showError(error.message); setBusy(false); }
}
async function send(event) {
  event.preventDefault();
  const text = $("text").value.trim();
  if (!text || busy || !sessionId) return;
  setBusy(true); showError("");
  try {
    render(await api("/api/sessions/" + sessionId + "/messages", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text}),
    }));
    $("text").value = "";
    $("text").focus();
  } catch (error) { showError(error.message); setBusy(false); }
}
$("start").addEventListener("click", start);
$("new").addEventListener("click", start);
$("composer").addEventListener("submit", send);
$("text").addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey) send(event);
});
$("toggle-report").addEventListener("click", () => {
  const report = $("report");
  const showing = report.style.display === "block";
  report.style.display = showing ? "none" : "block";
  $("toggle-report").textContent = showing ? "Show report" : "Hide report";
});
loadCatalog().catch(error => showError(error.message));
</script>
</body>
</html>
"""
