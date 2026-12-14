"""Direct Streamable-HTTP MCP client for Valency MCP (https://mcp.valency.io/).

Implements the standard MCP lifecycle over HTTP+JSON/SSE:
  1. POST initialize -> negotiate protocolVersion & optional Mcp-Session-Id
  2. POST notifications/initialized
  3. POST tools/list & tools/call (list_sources, semantic_search_papers, etc.)

Reads VALENCY_TOKEN from environment or local `.env` (gitignored). Never logs
or writes the bearer token to disk.
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


VALENCY_MCP_URL = "https://mcp.valency.io/"
DEFAULT_PROTOCOL_VERSION = "2025-11-25"

# Targeted scientific queries grounding CorrelateSafe's 4 empirical discoveries
CORRELATESAFE_VALENCY_QUERIES: Dict[str, List[Dict[str, str]]] = {
    "brass": [
        {
            "topic": "4Q-BSD surface topography vs atomic-number contrast",
            "query": "four-quadrant backscattered electron detector shape from shading surface topography atomic number contrast SEM",
        },
        {
            "topic": "Correlative SEM AFM EDS duplex alpha/beta brass characterization",
            "query": "duplex alpha beta brass copper zinc alloy microstructure SEM EDS AFM polishing relief",
        },
    ],
    "polymer": [
        {
            "topic": "AFM force spectroscopy deflection sensitivity calibration PS/LDPE",
            "query": "atomic force microscopy cantilever deflection sensitivity calibration nanomechanical modulus polymer blend PS LDPE",
        },
        {
            "topic": "Low-voltage 7.5 kV vs 15 kV SEM polymer thin film contrast",
            "query": "low voltage scanning electron microscopy polymer thin film contrast beam penetration silicon substrate",
        },
        {
            "topic": "15 kV EDS interaction volume thin polymer film on silicon substrate",
            "query": "EDS electron beam interaction volume thin polymer film silicon substrate carbon X-ray attenuation",
        },
    ],
    "wire": [
        {
            "topic": "Nb3Sn superconducting wire Cu matrix Ta diffusion barrier microstructure",
            "query": "Nb3Sn superconducting wire microstructure tantalum diffusion barrier copper matrix SEM EDS",
        },
        {
            "topic": "Cross-modal SEM AFM registration drift correction",
            "query": "correlative SEM AFM image registration alignment drift correction microscopy",
        },
    ],
}


def load_token_from_env(env_path: Optional[Path] = None) -> Optional[str]:
    """Read VALENCY_TOKEN from process environment or gitignored `.env` file."""
    tok = os.environ.get("VALENCY_TOKEN", "").strip()
    if tok:
        return tok
    candidate = env_path or (Path(__file__).resolve().parents[2] / ".env")
    if candidate.exists():
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "VALENCY_TOKEN":
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    return None


def parse_mcp_http_body(raw_text: str) -> Dict[str, Any]:
    """Parse either plain JSON-RPC response or Server-Sent Events (text/event-stream)."""
    txt = raw_text.strip()
    if not txt:
        return {}
    if txt.startswith("{"):
        return json.loads(txt)
    # SSE stream: collect last JSON `data:` payload with result/error
    last_obj: Dict[str, Any] = {}
    for line in txt.splitlines():
        line = line.strip()
        if line.startswith("data:"):
            payload = line[5:].strip()
            if payload and payload != "[DONE]":
                try:
                    obj = json.loads(payload)
                    if isinstance(obj, dict):
                        last_obj = obj
                except json.JSONDecodeError:
                    continue
    return last_obj


class ValencyMCPClient:
    """Minimal zero-dependency Streamable HTTP MCP client for Valency."""

    def __init__(self, token: str, url: str = VALENCY_MCP_URL, timeout: int = 30) -> None:
        self._token = token
        self.url = url
        self.timeout = timeout
        self.protocol_version: str = DEFAULT_PROTOCOL_VERSION
        self.session_id: Optional[str] = None
        self._req_id = 0
        self.server_info: Dict[str, Any] = {}

    def _headers(self, include_proto: bool = True) -> Dict[str, str]:
        h = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": "CorrelateSafe/0.1.0",
        }
        if include_proto and self.protocol_version:
            h["MCP-Protocol-Version"] = self.protocol_version
        if self.session_id:
            h["Mcp-Session-Id"] = self.session_id
        return h

    def _post(self, payload: Dict[str, Any], include_proto: bool = True) -> Tuple[Dict[str, Any], Dict[str, str]]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.url, data=data, headers=self._headers(include_proto), method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            if "mcp-session-id" in hdrs:
                self.session_id = hdrs["mcp-session-id"]
            body = resp.read().decode("utf-8", errors="replace")
            return parse_mcp_http_body(body), hdrs

    def initialize(self) -> Dict[str, Any]:
        self._req_id += 1
        resp, _ = self._post(
            {
                "jsonrpc": "2.0",
                "id": self._req_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": DEFAULT_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "correlatesafe", "version": "0.1.0"},
                },
            },
            include_proto=False,
        )
        res = resp.get("result", {})
        if isinstance(res, dict):
            self.protocol_version = str(res.get("protocolVersion", DEFAULT_PROTOCOL_VERSION))
            self.server_info = res.get("serverInfo", {})
        # Send notifications/initialized
        try:
            self._post({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        except Exception:
            pass
        return res

    def list_tools(self) -> List[Dict[str, Any]]:
        self._req_id += 1
        resp, _ = self._post({"jsonrpc": "2.0", "id": self._req_id, "method": "tools/list", "params": {}})
        return resp.get("result", {}).get("tools", [])

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._req_id += 1
        resp, _ = self._post(
            {
                "jsonrpc": "2.0",
                "id": self._req_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments or {}},
            }
        )
        if "error" in resp:
            raise RuntimeError(f"Valency MCP error on {name}: {resp['error']}")
        return resp.get("result", {})


def _extract_papers_from_tool_result(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Normalize paper records returned by Valency MCP tool content blocks."""
    # Valency may return structuredContent or JSON text inside content[*].text
    if isinstance(result.get("structuredContent"), dict):
        sc = result["structuredContent"]
        for key in ("papers", "results", "items"):
            if isinstance(sc.get(key), list):
                return sc[key]

    papers: List[Dict[str, Any]] = []
    for block in result.get("content", []):
        if not isinstance(block, dict):
            continue
        text = block.get("text", "")
        if not text:
            continue
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                papers.extend([p for p in parsed if isinstance(p, dict)])
            elif isinstance(parsed, dict):
                for key in ("papers", "results", "items", "data"):
                    if isinstance(parsed.get(key), list):
                        papers.extend([p for p in parsed[key] if isinstance(p, dict)])
                        break
                else:
                    papers.append(parsed)
        except json.JSONDecodeError:
            papers.append({"raw_text": text[:1200]})
    return papers


def sync_valency_citations(
    out_path: Optional[Path] = None,
    limit_per_query: int = 3,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Connect to Valency MCP, verify list_sources, run domain searches, and cache citations."""
    tok = token or load_token_from_env()
    if not tok:
        raise RuntimeError(
            "VALENCY_TOKEN not found. Save it in `.env` (VALENCY_TOKEN=...) or export VALENCY_TOKEN in your shell."
        )

    client = ValencyMCPClient(tok)
    init_res = client.initialize()
    tools = client.list_tools()
    tool_names = [t.get("name", "") for t in tools]
    tool_schemas = {t.get("name", ""): t.get("inputSchema", {}) for t in tools}

    sources_res = client.call_tool("list_sources", {}) if "list_sources" in tool_names else {}

    # Pick semantic search tool & inspect its exact parameter names
    search_tool = "semantic_search_papers" if "semantic_search_papers" in tool_names else (
        "search_by_abstract" if "search_by_abstract" in tool_names else tool_names[0]
    )
    props = tool_schemas.get(search_tool, {}).get("properties", {})
    q_param = "query" if "query" in props else next(iter(props.keys()), "query")
    limit_param = "limit" if "limit" in props else ("top_k" if "top_k" in props else ("k" if "k" in props else None))

    citations_by_sample: Dict[str, List[Dict[str, str]]] = {"brass": [], "polymer": [], "wire": []}
    raw_trace: List[Dict[str, Any]] = []

    for sample_key, q_list in CORRELATESAFE_VALENCY_QUERIES.items():
        for q_item in q_list:
            args: Dict[str, Any] = {q_param: q_item["query"]}
            if limit_param:
                args[limit_param] = limit_per_query
            res = client.call_tool(search_tool, args)
            papers = _extract_papers_from_tool_result(res)
            raw_trace.append(
                {
                    "sample": sample_key,
                    "topic": q_item["topic"],
                    "tool": search_tool,
                    "query": q_item["query"],
                    "n_returned": len(papers),
                }
            )
            for idx, p in enumerate(papers[:limit_per_query], start=1):
                title = str(p.get("title") or p.get("paper_title") or q_item["topic"])
                doi = str(p.get("doi") or p.get("arxiv_id") or p.get("id") or "")
                year = str(p.get("year") or p.get("published_year") or p.get("published") or "")[:4]
                authors = p.get("authors")
                if isinstance(authors, list):
                    auth_str = ", ".join(str(a.get("name", a) if isinstance(a, dict) else a) for a in authors[:3])
                    if len(authors) > 3:
                        auth_str += " et al."
                else:
                    auth_str = str(authors or "")
                venue = str(p.get("venue") or p.get("journal") or p.get("source") or "Valency MCP")
                abstract = str(p.get("abstract") or p.get("snippet") or p.get("raw_text") or "")[:280].replace("\n", " ").strip()
                src_str = " · ".join(x for x in [auth_str, venue, year, f"ID/DOI: {doi}" if doi else ""] if x)
                citations_by_sample[sample_key].append(
                    {
                        "id": f"VALENCY-{sample_key.upper()}-{len(citations_by_sample[sample_key]) + 1}",
                        "title": title,
                        "source": src_str or "Valency MCP",
                        "relevance": f"[{q_item['topic']}] {abstract}" if abstract else q_item["topic"],
                        "retrieved_via": f"Valency MCP ({search_tool})",
                    }
                )

    payload = {
        "mcp_server": VALENCY_MCP_URL,
        "protocol_version": client.protocol_version,
        "server_info": client.server_info,
        "available_tools_count": len(tool_names),
        "list_sources_verified": bool(sources_res),
        "search_tool_used": search_tool,
        "query_trace": raw_trace,
        "citations": citations_by_sample,
    }

    target = out_path or (Path(__file__).resolve().parents[2] / "docs" / "valency_citations.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
