#!/usr/bin/env python3
"""Launch the CorrelateSafe MCP JSON-RPC 2.0 stdio server.

Usage:
  .venv/bin/python scripts/correlatesafe_mcp.py
  .venv/bin/python scripts/correlatesafe_mcp.py --report outputs/correlatesafe_report.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

from correlatesafe.mcp_server import serve_stdio


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the CorrelateSafe MCP server over stdio.")
    parser.add_argument("--report", type=Path, default=None, help="Optional path to correlatesafe_report.json")
    args = parser.parse_args()
    serve_stdio(report_path=args.report)


if __name__ == "__main__":
    main()
