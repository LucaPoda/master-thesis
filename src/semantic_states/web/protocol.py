"""Versioned WebSocket/REST protocol builders (v4.0-ros-ready)."""

from __future__ import annotations

from typing import Any, Mapping, Optional

from semantic_states import PROTOCOL_VERSION
from semantic_states.core.snapshot import snapshot_to_dict
from semantic_states.core.types import CommandAck, CommandResult, StateSnapshot


def make_snapshot_msg(snap: StateSnapshot) -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "type": "snapshot",
        "data": snapshot_to_dict(snap),
    }


def make_command_ack_msg(ack: CommandAck) -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "type": "command_ack",
        "cmd_id": ack.cmd_id,
        "accepted": ack.accepted,
        "status": ack.status,
        "reason": ack.reason,
    }


def make_command_result_msg(res: CommandResult) -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "type": "command_result",
        "cmd_id": res.cmd_id,
        "ok": res.ok,
        "status": res.status,
        "payload": dict(res.payload),
        "error": res.error,
    }


def make_status_msg(
    status: str,
    message: str = "",
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "type": "status",
        "status": status,
        "message": message,
    }
    if extra:
        msg["extra"] = dict(extra)
    return msg


__all__ = [
    "make_command_ack_msg",
    "make_command_result_msg",
    "make_snapshot_msg",
    "make_status_msg",
]
