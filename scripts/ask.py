#!/usr/bin/env python3
"""Interactive / single-shot CLI for the CorrelateSafe Microscope Copilot (MCP-backed).

Usage:
  .venv/bin/python scripts/ask.py --sample brass --query "Find Cu-rich regions with notable surface relief"
  .venv/bin/python scripts/ask.py --sample brass --query "Find Cu-rich regions" --live-valency
  .venv/bin/python scripts/ask.py --sample polymer_fine --query "Report Young's modulus in GPa"
  .venv/bin/python scripts/ask.py --interactive --sample polymer_fine
"""

from __future__ import annotations

import argparse
from pathlib import Path

from correlatesafe.copilot import CorrelateSafeCopilot
from correlatesafe.mcp_server import CorrelateSafeToolRuntime


def _print_turn(turn) -> None:
    tools = ", ".join(t["name"] for t in turn.tool_calls)
    print(f"\n=== CorrelateSafe Copilot [Turn {turn.turn_index} | {turn.resolved_sample}] ===")
    print(f"MCP Tools Called : {tools}")
    print(f"Guardrail Verdict: {turn.guardrail_verdict}")
    print("-" * 72)
    print(turn.answer_text)
    if turn.citations:
        print("\nGrounded Valency MCP Citations:")
        for c in turn.citations[:3]:
            print(f"  [{c.get('id', 'REF')}] {c.get('title', '')}")
            if c.get("source"):
                print(f"       {c['source']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Query CorrelateSafe's MCP-backed correlative microscope copilot.")
    parser.add_argument("--sample", choices=["brass", "polymer_fine", "polymer_broad", "wire"], default=None)
    parser.add_argument("--query", type=str, default="", help="Natural-language microscopy question.")
    parser.add_argument("--report", type=Path, default=None, help="Optional path to correlatesafe_report.json")
    parser.add_argument("--live-valency", action="store_true", help="Query live mcp.valency.io using VALENCY_TOKEN")
    parser.add_argument("--use-claude", action="store_true", help="Optionally polish verified tool output via Claude")
    parser.add_argument("--interactive", action="store_true", help="Launch a stateful multi-turn REPL session")
    args = parser.parse_args()

    runtime = CorrelateSafeToolRuntime(report_path=args.report)
    copilot = CorrelateSafeCopilot(
        runtime=runtime,
        default_sample=args.sample or "brass",
        live_valency=args.live_valency,
        use_claude=args.use_claude,
    )

    if args.interactive:
        print("CorrelateSafe Multi-Turn Copilot (type 'exit' or 'quit' to stop).")
        while True:
            try:
                q = input(f"\n[{copilot.active_sample}] > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q or q.lower() in ("exit", "quit"):
                break
            turn = copilot.ask(q)
            _print_turn(turn)
        return

    if not args.query:
        parser.error("Provide --query '...' or use --interactive.")
    turn = copilot.ask(args.query, sample_id=args.sample)
    _print_turn(turn)


if __name__ == "__main__":
    main()
