"""Small Ollama-only agent for learning tool calling and agent state."""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ollama import chat


MODEL = "llama3.2"
MAX_STEPS = 6


@dataclass
class AgentState:
    messages: list[dict] = field(default_factory=list)
    tool_results: list[dict] = field(default_factory=list)
    steps_used: int = 0


class OllamaAgent:
    def __init__(self, model: str = MODEL, workspace: Path | None = None):
        self.model = model
        self.workspace = (workspace or Path.cwd()).resolve()
        self.state = AgentState(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful local agent. Use tools when they are useful. "
                        "When a task is complete, give a concise final answer."
                    ),
                }
            ]
        )

    def calculate(self, expression: str) -> str:
        """Calculate an arithmetic expression using numbers and +, -, *, /, %, and **."""
        binary_ops: dict[type[ast.operator], Callable[[object, object], object]] = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.Mod: operator.mod,
            ast.Pow: operator.pow,
        }
        unary_ops: dict[type[ast.unaryop], Callable[[object], object]] = {
            ast.UAdd: operator.pos,
            ast.USub: operator.neg,
        }

        def evaluate(node: ast.AST) -> object:
            if isinstance(node, ast.Expression):
                return evaluate(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return node.value
            if isinstance(node, ast.BinOp) and type(node.op) in binary_ops:
                left = evaluate(node.left)
                right = evaluate(node.right)
                return binary_ops[type(node.op)](left, right)
            if isinstance(node, ast.UnaryOp) and type(node.op) in unary_ops:
                return unary_ops[type(node.op)](evaluate(node.operand))
            raise ValueError("Only basic arithmetic is allowed")

        try:
            result = evaluate(ast.parse(expression, mode="eval"))
            return str(result)
        except (SyntaxError, ValueError, ZeroDivisionError, TypeError) as exc:
            return f"Error: {exc}"

    def save_note(self, filename: str, content: str) -> str:
        """Save text content to a file inside the agent workspace."""
        try:
            path = self._workspace_path(filename)
            path.write_text(content, encoding="utf-8")
            return f"Saved note to {path.name}"
        except (OSError, ValueError) as exc:
            return f"Error: {exc}"

    def read_note(self, filename: str) -> str:
        """Read text content from a file inside the agent workspace."""
        try:
            path = self._workspace_path(filename)
            return path.read_text(encoding="utf-8")
        except (OSError, UnicodeError, ValueError) as exc:
            return f"Error: {exc}"

    def _workspace_path(self, filename: str) -> Path:
        relative = Path(filename)
        if relative.is_absolute():
            raise ValueError("Filename must be relative to the workspace")
        path = (self.workspace / relative).resolve()
        if path != self.workspace and self.workspace not in path.parents:
            raise ValueError("Filename must stay inside the agent workspace")
        return path

    def run(self, user_prompt: str) -> str:
        self.state.messages.append({"role": "user", "content": user_prompt})
        tools = [self.calculate, self.save_note, self.read_note]
        tool_functions = {
            tool.__name__: tool
            for tool in tools
        }

        for step in range(MAX_STEPS):
            self.state.steps_used = step + 1
            response = chat(
                model=self.model,
                messages=self.state.messages,
                tools=tools,
            )
            message = response.message
            tool_calls = getattr(message, "tool_calls", None) or []

            # Keep the assistant tool-call turn in the conversation.
            self.state.messages.append(message)

            if not tool_calls:
                content = getattr(message, "content", "") or ""
                return content

            for tool_call in tool_calls:
                function = getattr(tool_call, "function", None)
                name = getattr(function, "name", "")
                arguments = getattr(function, "arguments", {}) or {}
                print(f"[Step {step + 1}] Calling {name}({arguments})")

                tool = tool_functions.get(name)
                if tool is None:
                    result = f"Error: Unknown tool '{name}'"
                else:
                    try:
                        result = tool(**arguments)
                    except (TypeError, ValueError) as exc:
                        result = f"Error: Invalid tool arguments: {exc}"

                print(f"  -> {result}")
                self.state.tool_results.append(
                    {"tool": name, "arguments": arguments, "result": str(result)}
                )
                self.state.messages.append({"role": "tool", "content": str(result)})

        return f"Stopped: execution limit of {MAX_STEPS} steps reached."


def main() -> None:
    agent = OllamaAgent(workspace=Path.cwd())
    print(f"Ollama agent ready (model: {agent.model}). Type 'exit' to quit.")

    while True:
        try:
            prompt = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt.lower() in {"exit", "quit"}:
            break
        if prompt:
            try:
                print(f"\nAgent: {agent.run(prompt)}")
            except Exception as exc:
                print(f"\nAgent error: {exc}")


if __name__ == "__main__":
    main()
