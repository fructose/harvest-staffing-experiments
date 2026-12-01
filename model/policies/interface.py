"""A policy receives only the observed state, never a private external path."""

from typing import Protocol
from ..domain import Decision, State


class Policy(Protocol):
    def decide(self, state: State) -> Decision: ...
