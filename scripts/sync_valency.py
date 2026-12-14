#!/usr/bin/env python3
"""Sync live scientific citations from Valency MCP (https://mcp.valency.io/) into docs/valency_citations.json."""

from __future__ import annotations

from correlatesafe.valency_client import sync_valency_citations


def main() -> None:
    res = sync_valency_citations(limit_per_query=3)
    print(f"Valency MCP connected! Protocol={res['protocol_version']} | Tools={res['available_tools_count']} | list_sources={res['list_sources_verified']}")
    print(f"Search tool used: {res['search_tool_used']}")
    for k, items in res["citations"].items():
        print(f"  [{k}] {len(items)} verified citations saved:")
        for c in items[:2]:
            print(f"    - {c['id']}: {c['title'][:90]} ({c['source'][:60]})")
    print("\nSaved to docs/valency_citations.json. Now re-run `.venv/bin/python scripts/run_all.py` to embed them in the HTML explorer & JSON report!")


if __name__ == "__main__":
    main()
