"""The entire contract between a coding agent and an evaluation runner."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class CommandResult:
    output: str
    returncode: int


class Environment(Protocol):
    cwd: str

    def execute(self, command: str, *, timeout: int = 120) -> CommandResult: ...


@dataclass(frozen=True)
class AgentConfig:
    model: str
    max_steps: int = 50
    max_cost: float = 3.0
    config_file: str | None = None
    reasoning_effort: str = "medium"
    planning: bool = False


@dataclass(frozen=True)
class AgentResult:
    exit_status: str
    steps: int
    cost: float


class Agent(Protocol):
    def run(self, problem: str, env: Environment, output_dir: Path) -> AgentResult:
        """Edit the checkout through env. The runner collects the resulting git diff."""
        ...
