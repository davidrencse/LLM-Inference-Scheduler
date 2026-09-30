from __future__ import annotations

from .types import RequestState as S

TERMINAL = frozenset({S.COMPLETED, S.REJECTED, S.EXPIRED, S.CANCELLED, S.FAILED})
_ABORT = frozenset({S.FAILED, S.CANCELLED, S.EXPIRED})

TRANSITIONS: dict[S, frozenset[S]] = {
    S.RECEIVED: frozenset({S.VALIDATED, S.REJECTED}),
    S.VALIDATED: frozenset({S.QUEUED, S.REJECTED}),
    S.QUEUED: frozenset({S.RESERVED}) | _ABORT,
    S.RESERVED: frozenset({S.DISPATCHING, S.QUEUED}) | _ABORT,
    S.DISPATCHING: frozenset({S.RUNNING, S.STREAMING, S.COMPLETED, S.QUEUED}) | _ABORT,
    S.RUNNING: frozenset({S.STREAMING, S.COMPLETED}) | _ABORT,
    S.STREAMING: frozenset({S.COMPLETED}) | _ABORT,
    **{s: frozenset() for s in TERMINAL},
}


class IllegalTransition(RuntimeError):
    pass


def advance(current: S, new: S) -> S:
    if new not in TRANSITIONS[current]:
        raise IllegalTransition(f"{current} -> {new}")
    return new
