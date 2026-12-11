"""Protect SWE-ReX's persistent shell from literal exit commands in Bash actions."""

import re

import bashlex
from sweagent.tools.parsing import FunctionCallingParser

SHELL_DESCRIPTION = (
    " Commands normally share a persistent shell (including cwd and exported variables). "
    "Actions containing a literal exit or logout command run in a subshell so the session "
    "survives; filesystem changes persist, but cwd/environment changes in that action do not. "
    "Use submit to finish the task."
)


def isolate_exit(command: str) -> str:
    class ExitVisitor(bashlex.ast.nodevisitor):
        found = False

        def visitcommand(self, node, parts):
            words = [part.word for part in parts if part.kind == "word"]
            if words and words[0] in {"command", "builtin"}:
                words = words[1:]
                if words and words[0] == "--":
                    words = words[1:]
            if words and words[0] in {"exit", "logout"}:
                self.found = True

    visitor = ExitVisitor()
    try:
        for tree in bashlex.parse(command):
            visitor.visit(tree)
        needs_subshell = visitor.found
    except Exception:  # noqa: BLE001 - bashlex rejects some valid Bash syntax
        # Never reject an action because this parser cannot classify it. If it
        # contains an exit at a command boundary, isolate it and let Bash run it.
        # In particular, quoted heredocs are unsupported by this bashlex version;
        # words such as print('exit') in their bodies are not shell exits.
        needs_subshell = bool(
            re.search(
                r"(?:^|[;\n&|()])\s*(?:(?:then|do|else)\s+)?"
                r"(?:(?:builtin|command)\s+(?:--\s+)?)?(?:exit|logout)(?=\s|[;&|)]|$)",
                command,
            )
        )
    return f"(\n{command}\n)" if needs_subshell else command


class PersistentShellParser(FunctionCallingParser):
    def _parse_tool_call(self, tool_call, commands):
        action = super()._parse_tool_call(tool_call, commands)
        return isolate_exit(action) if tool_call["function"]["name"] == "bash" else action


def protect_shell(tools):
    if not isinstance(tools.parse_function, FunctionCallingParser):
        return
    # Preserve native argument validation and all non-Bash tool invocations.
    tools.parse_function = PersistentShellParser(**tools.parse_function.model_dump())
    for tool in tools.tools:
        if tool["function"]["name"] == "bash":
            tool["function"]["description"] = (
                tool["function"].get("description", "") + SHELL_DESCRIPTION
            )
