"""Thread-safe in-process CommandBus with immediate E-Stop preemption."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable, Optional

from semantic_states.core.types import CommandAck, CommandResult, RobotCommand


class InProcessCommandBus:
    """Local thread-safe CommandBus used by Sim2D, Panda3D, CLI, and Web UI.

    Submitting `cmd_type == "estop"` immediately clears queued commands, invokes
    any registered cancel callback, and marks the active command as cancelled.
    """

    def __init__(
        self,
        max_queue_size: int = 128,
        on_cancel: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._max_queue_size = max(1, int(max_queue_size))
        self._queue: deque[RobotCommand] = deque()
        self._active: Optional[RobotCommand] = None
        self._results: dict[str, CommandResult] = {}
        self._estop_active = False
        self._on_cancel = on_cancel

    @property
    def estop_active(self) -> bool:
        with self._lock:
            return self._estop_active

    @property
    def active_command(self) -> Optional[RobotCommand]:
        with self._lock:
            return self._active

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def submit(self, cmd: RobotCommand) -> CommandAck:
        cb: Optional[Callable[[str], None]] = None
        if cmd.cmd_type == "estop":
            with self._lock:
                self._estop_active = True
                # Cancel queued commands
                while self._queue:
                    qcmd = self._queue.popleft()
                    self._results[qcmd.cmd_id] = CommandResult(
                        cmd_id=qcmd.cmd_id,
                        ok=False,
                        status="estop",
                        error="Preempted by estop",
                    )
                if self._active is not None:
                    self._results[self._active.cmd_id] = CommandResult(
                        cmd_id=self._active.cmd_id,
                        ok=False,
                        status="estop",
                        error="Preempted by estop",
                    )
                    self._active = None
                self._results[cmd.cmd_id] = CommandResult(
                    cmd_id=cmd.cmd_id,
                    ok=True,
                    status="done",
                    payload={"estop_active": True, "ts": time.time()},
                )
                cb = self._on_cancel
                self._cond.notify_all()
            if cb is not None:
                cb("estop")
            return CommandAck(cmd_id=cmd.cmd_id, accepted=True, status="running", reason="estop_preempt")

        with self._lock:
            if cmd.cmd_type == "reset":
                self._estop_active = False
            elif self._estop_active and cmd.cmd_type not in ("resume",):
                return CommandAck(
                    cmd_id=cmd.cmd_id,
                    accepted=False,
                    status="rejected",
                    reason="estop_active",
                )
            if len(self._queue) >= self._max_queue_size:
                return CommandAck(
                    cmd_id=cmd.cmd_id,
                    accepted=False,
                    status="rejected",
                    reason="queue_full",
                )
            if cmd.cmd_type == "resume":
                self._estop_active = False
            self._queue.append(cmd)
            self._cond.notify_all()
        return CommandAck(cmd_id=cmd.cmd_id, accepted=True, status="queued")

    def cancel_active(self, reason: str = "estop") -> None:
        cb: Optional[Callable[[str], None]] = None
        with self._lock:
            if reason == "estop":
                self._estop_active = True
            while self._queue:
                qcmd = self._queue.popleft()
                self._results[qcmd.cmd_id] = CommandResult(
                    cmd_id=qcmd.cmd_id,
                    ok=False,
                    status="estop" if reason == "estop" else "cancelled",
                    error=reason,
                )
            if self._active is not None:
                self._results[self._active.cmd_id] = CommandResult(
                    cmd_id=self._active.cmd_id,
                    ok=False,
                    status="estop" if reason == "estop" else "cancelled",
                    error=reason,
                )
                self._active = None
            cb = self._on_cancel
            self._cond.notify_all()
        if cb is not None:
            cb(reason)

    def clear_estop(self) -> None:
        with self._lock:
            self._estop_active = False
            self._cond.notify_all()

    def poll_next(self) -> Optional[RobotCommand]:
        with self._lock:
            if not self._queue:
                return None
            cmd = self._queue.popleft()
            self._active = cmd
            return cmd

    def complete(self, result: CommandResult) -> None:
        with self._lock:
            self._results[result.cmd_id] = result
            if self._active is not None and self._active.cmd_id == result.cmd_id:
                self._active = None
            self._cond.notify_all()

    def get_result(self, cmd_id: str) -> Optional[CommandResult]:
        with self._lock:
            return self._results.get(cmd_id)

    def wait_for_result(self, cmd_id: str, timeout: Optional[float] = None) -> Optional[CommandResult]:
        deadline = None if timeout is None else (time.monotonic() + float(timeout))
        with self._cond:
            while cmd_id not in self._results:
                if deadline is None:
                    self._cond.wait()
                else:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        return None
                    self._cond.wait(timeout=rem)
            return self._results[cmd_id]
