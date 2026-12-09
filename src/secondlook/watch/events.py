"""T53: events of the watch loop: a readable line, a JSON line, and a ring buffer for the web page."""
from __future__ import annotations

import collections
import hashlib
import json
import queue
import threading
from collections.abc import Callable
from pathlib import Path


def redact(text) -> str:
    """T243 (C-30): what the user said or typed is not written to the log: its length and a short hash (equal texts have equal hashes)."""
    s = str(text or "")
    return f"<{len(s)} chars #{hashlib.sha256(s.encode()).hexdigest()[:8]}>"


def format_event(ev: dict) -> str:
    t = f"[{ev.get('t', 0.0):7.1f}s]"
    k = ev["type"]
    if k == "alert":
        s = ev.get("sentence")
        tail = f' "{s}"' if s else (f" (sentence skipped: {ev['sentence_skipped_reason']})" if ev.get("sentence_skipped_reason") else "")
        return f"{t} ALERT {ev['label']}  P(yes)={ev['p_yes']:.2f}{tail}"
    if k == "alert_sentence":
        return f'{t} SENTENCE {", ".join(ev["labels"])}: "{ev["sentence"]}"'
    if k == "decision":
        probs = "  ".join(f"{o}={p:.2f}" for o, p in ev["probs"].items())
        return f"{t} DECISION {ev['label']}: {ev['chosen']}   ({probs})"
    if k == "instruction":
        dec = ev.get("decide")
        d = f"  decide {dec['when']!r}: {dec['options']}" if dec else ""
        rep = f"  repairs {ev['repairs']}" if ev.get("repairs") else ""
        return (f"{t} INSTRUCTION {redact(ev['text'])} -> {ev['mode']}; watching {ev['labels']}{d}{rep}"
                f"  (plan {ev['plan_s']:.2f}s, applied {ev['delay_s']:.2f}s after arrival)")
    if k == "decision_dropped":
        return f"{t} DECISION DROPPED: {ev['reason']}"
    if k == "plan_error":
        return f"{t} PLAN REJECTED {redact(ev['text'])}: {redact(ev.get('error'))}  (watch list unchanged)"
    if k == "memory_answer":
        return (f"{t} MEMORY ANSWER question {redact(ev.get('question'))} answer {redact(ev.get('answer'))} "
                f"(rows {ev.get('n')}, observed {ev.get('observed')}, voice {ev.get('voice')})")
    return f"{t} {k} {json.dumps({a: b for a, b in ev.items() if a not in ('type', 't')})}"


class EventHub:
    """Fan-out of events: stdout line, JSONL file, ring buffer (thread-safe).

    T267 (C4, W41): `lock` guards the ring and the subscriber list only (short holds: `recent()` never waits for a file write). With
    `defer` the stdout line and the JSONL line are written by a thread of their own ("hub-log"), in the order of the events, so the
    emitting thread does not wait for the disk or the terminal; `flush()` waits until every event so far is written."""

    def __init__(self, out: Callable[[str], None] | None = print, jsonl: str | Path | None = None,
                 keep: int = 200, defer: bool = False) -> None:
        self.out = out
        self.ring: collections.deque = collections.deque(maxlen=keep)
        self.lock = threading.Lock()
        self._flock = threading.Lock()      # the file and the stdout line of one event stay together
        self.f = None
        self.write_errors = 0
        if jsonl:
            Path(jsonl).parent.mkdir(parents=True, exist_ok=True)
            self.f = open(jsonl, "a", buffering=1)  # noqa: SIM115 - closed in close()
        self._wq: queue.Queue | None = None
        self._writer: threading.Thread | None = None
        if defer and (out is not None or self.f is not None):
            self._wq = queue.Queue()
            self._writer = threading.Thread(target=self._write_run, name="hub-log", daemon=True)
            self._writer.start()

    def __call__(self, ev: dict) -> None:
        self.remember(ev)
        self.write(ev)

    def remember(self, ev: dict) -> None:
        """The ring (for the pages' event list)."""
        with self.lock:
            self.ring.append(ev)

    def write(self, ev: dict) -> None:
        """The JSONL line and the stdout line: now, or (`defer`) by the writer thread."""
        if self._wq is not None:
            self._wq.put(dict(ev))      # a copy: a later change to the event does not reach the line
        else:
            self._write_now(ev)

    def _write_now(self, ev: dict) -> None:
        with self._flock:
            if self.f:
                self.f.write(json.dumps(ev) + "\n")
            if self.out:
                self.out(format_event(ev))

    def _write_run(self) -> None:
        wq = self._wq
        while True:
            ev = wq.get()
            try:
                if ev is None:
                    return
                self._write_now(ev)
            except Exception as e:  # noqa: BLE001 - a line that cannot be written must not stop the writer
                self.write_errors += 1
                if self.write_errors == 1 or self.write_errors % 100 == 0:      # the type only: an event may hold user text
                    print(f"[lv-live] event hub: a {ev.get('type')} event was not written: {type(e).__name__} "
                          f"({self.write_errors} so far)", flush=True)
            finally:
                wq.task_done()

    def flush(self) -> None:
        """Wait until every event handed to `write` so far is written (a no-op without `defer`)."""
        if self._wq is not None and self._writer is not None and self._writer.is_alive():
            self._wq.join()

    def recent(self) -> list[dict]:
        with self.lock:
            return list(self.ring)

    def close(self) -> None:
        if self._wq is not None and self._writer is not None and self._writer.is_alive():
            self._wq.put(None)
            self._writer.join(timeout=10.0)
        with self._flock:
            if self.f:
                self.f.close()
                self.f = None
