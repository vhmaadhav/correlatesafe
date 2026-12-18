"""Milestone 3 — Runnable CorrelateSafe MCP Server (JSON-RPC 2.0 over stdio).

Implements the Model Context Protocol (`2025-11-25`) over stdin/stdout with zero
third-party server dependencies, exposing 7 physics-verified correlative
microscopy tools backed by CorrelateSafe's report and live Valency MCP:
  1. list_specimens
  2. get_alignment_and_drift_audit
  3. audit_eds_spectrum
  4. inspect_region
  5. recommend_next_scan
  6. verify_scientific_claim
  7. query_valency_literature

Can be launched directly by Claude Desktop, Antigravity, Cursor, or any MCP
client via `python scripts/correlatesafe_mcp.py`, or invoked in-process via
`CorrelateSafeToolRuntime` by `CorrelateSafeCopilot` and unit tests.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .attribution import verify_scientific_claim
from .planner import get_literature_citations
from .valency_client import ValencyMCPClient, load_token_from_env

PROTOCOL_VERSION = "2025-11-25"
SUPPORTED_PROTOCOLS = {"2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"}
VALID_SAMPLES = {"brass", "polymer_fine", "polymer_broad", "wire"}
VALID_TOOLS = {
    "list_specimens",
    "get_alignment_and_drift_audit",
    "audit_eds_spectrum",
    "inspect_region",
    "recommend_next_scan",
    "verify_scientific_claim",
    "query_valency_literature",
}
SERVER_INFO = {"name": "correlatesafe-mcp", "version": "0.2.1"}

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "list_specimens",
        "description": "List all verified FusionScope specimens (brass, polymer_fine, polymer_broad, wire) with FOVs, channels, and active refusals.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_alignment_and_drift_audit",
        "description": "Return Pillar 1 cross-modal alignment shifts, PSR/ZNCC/quadrant uncertainty, negative-control refusals, and LOQO-CV non-rigid slow-scan AFM drift model for a specimen.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sample_id": {"type": "string", "enum": ["brass", "polymer_fine", "polymer_broad", "wire"]},
            },
            "required": ["sample_id"],
        },
    },
    {
        "name": "audit_eds_spectrum",
        "description": "Return Pillar 2A raw 2048-channel EDS spectral cube verification (Bremsstrahlung-subtracted net counts, peak checks, and off-by-one Z13_Al=Si bug audit).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sample_id": {"type": "string", "enum": ["brass", "polymer_fine", "polymer_broad", "wire"]},
            },
            "required": ["sample_id"],
        },
    },
    {
        "name": "inspect_region",
        "description": "Inspect a stage coordinate (x_um, y_um) on a specimen and return the nearest attributed features, supporting/conflicting channels, BSD error budget, and calibration caveats.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sample_id": {"type": "string", "enum": ["brass", "polymer_fine", "polymer_broad", "wire"]},
                "x_um": {"type": "number", "description": "Stage X coordinate in micrometers."},
                "y_um": {"type": "number", "description": "Stage Y coordinate in micrometers."},
            },
            "required": ["sample_id", "x_um", "y_um"],
        },
    },
    {
        "name": "recommend_next_scan",
        "description": "Answer a plain-language microscopy goal with ranked FusionScope target stage coordinates (um), recommended modality, scan-time estimate, uncertainty notes, and deterministic claim guardrails.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sample_id": {"type": "string", "enum": ["brass", "polymer_fine", "polymer_broad", "wire"]},
                "query": {"type": "string", "description": "Natural-language measurement goal."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
            },
            "required": ["sample_id", "query"],
        },
    },
    {
        "name": "verify_scientific_claim",
        "description": "Run the deterministic Rakshak-Edge claim verifier to refuse uncalibrated GPa moduli, phantom Polymer EDS elements, unmeasured Wire Jc/wt%, uncertified registrations, or nonexistent Wire BSD.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sample_id": {"type": "string", "enum": ["brass", "polymer_fine", "polymer_broad", "wire", "any"]},
                "claim": {"type": "string"},
            },
            "required": ["sample_id", "claim"],
        },
    },
    {
        "name": "query_valency_literature",
        "description": "Retrieve peer-reviewed literature citations with DOIs from Valency MCP (live when VALENCY_TOKEN is set and live=true, else cached verified Valency DOIs).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sample_id": {"type": "string", "enum": ["brass", "polymer_fine", "polymer_broad", "wire"]},
                "query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 6, "default": 3},
                "live": {"type": "boolean", "default": False},
            },
            "required": ["sample_id"],
        },
    },
]


def _score_tiles_for_query(
    sample_id: str,
    tiles: List[Dict[str, Any]],
    query: str,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Deterministic client-consistent re-ranking over exported 64-tile physics feature tables."""
    q = query.lower()
    w = {"relief": 0.35, "comp": 0.35, "mech": 0.15, "dis": 0.15, "cu": 0.0, "zn": 0.0, "nb": 0.0, "ta": 0.0}
    if any(k in q for k in ("rough", "relief", "height", "topo", "scratch", "depth", "afm")):
        w["relief"] += 0.45
    if any(k in q for k in ("cu-rich", "cu rich", "copper")):
        w["cu"] = 0.60
        w["comp"] += 0.30
    if any(k in q for k in ("zn-rich", "zn rich", "zinc")):
        w["zn"] = 0.60
        w["comp"] += 0.30
    if any(k in q for k in ("composition", "phase", "eds", "element", "chemical", "boundary")):
        w["comp"] += 0.35
    if any(k in q for k in ("stiff", "soft", "ldpe", "ps ", "polymer", "mechanical", "adhesion", "fire", "modulus")):
        w["mech"] += 0.60
    if any(k in q for k in ("disagree", "uncertain", "ambiguous", "fail", "bsd", "verify")):
        w["dis"] += 0.50
    if any(k in q for k in ("filament", "nb3sn", "nb", "sn")):
        w["nb"] = 0.55
        w["comp"] += 0.30
    if any(k in q for k in ("ta", "tantalum", "barrier")):
        w["ta"] = 0.70
    if sample_id.startswith("polymer"):
        w["mech"] += 0.25

    ranked = []
    for t in tiles:
        m = t.get("metrics", {})
        score = (
            w["relief"] * float(m.get("topo_p85", 0.0))
            + w["comp"] * float(m.get("comp_p85", 0.0))
            + w["mech"] * float(m.get("mech_p85", 0.0))
            + w["dis"] * float(m.get("disagreement_p85", 0.0))
        )
        if sample_id == "brass":
            cu_z = float(m.get("cu_ratio_z", 0.0))
            score += w["cu"] * max(cu_z, 0.0) + w["zn"] * max(-cu_z, 0.0)
        elif sample_id == "wire":
            score += w["nb"] * float(m.get("nb_sn_boundary", 0.0)) + w["ta"] * float(m.get("ta_p90", 0.0))
        if not t.get("in_existing_afm", False):
            score += 0.25
        item = dict(t)
        item["priority_score"] = round(score, 3)
        ranked.append(item)

    ranked.sort(key=lambda r: r["priority_score"], reverse=True)
    out = []
    for i, r in enumerate(ranked[:top_k], start=1):
        r["rank"] = i
        out.append(r)
    return out


def _drift_summary(drift: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Nested (out-of-fold) LOQO-CV numbers and SEM-check accept flags; the optimistic number is shown separately."""
    if not drift:
        return None
    nested = drift.get("nested_cv") or {}
    sem = drift.get("independent_sem_check") or {}
    return {
        "non_rigid_accepted": drift.get("non_rigid_accepted"),
        "nested_rigid_zncc": nested.get("rigid_zncc"),
        "nested_selected_zncc": nested.get("selected_zncc"),
        "nested_zncc_gain": nested.get("zncc_gain"),
        "failing_folds": drift.get("failing_folds", []),
        "optimistic_selected_zncc_not_for_gate": drift.get("optimistic_selected_loqo_zncc"),
        "sem_check_multichannel_accepted": (sem.get("sem_check_multichannel_placement") or {}).get("accepted"),
        "sem_check_se_only_accepted": (sem.get("sem_check_se_only_placement") or {}).get("accepted"),
    }


class CorrelateSafeToolRuntime:
    """In-process execution engine for all 7 CorrelateSafe MCP tools."""

    def __init__(self, report: Optional[Dict[str, Any]] = None, report_path: Optional[Path] = None):
        if report is not None:
            self.report = report
        else:
            p = report_path or (Path(__file__).resolve().parents[2] / "outputs" / "correlatesafe_report.json")
            if not p.exists():
                raise FileNotFoundError(f"Report not found at {p}. Run scripts/run_all.py first.")
            self.report = json.loads(p.read_text(encoding="utf-8"))

    def _validate_sample(self, args: Dict[str, Any]) -> str:
        sid = args.get("sample_id")
        if not isinstance(sid, str) or sid not in VALID_SAMPLES:
            raise ValueError(f"Invalid sample_id {sid!r}; expected one of {sorted(VALID_SAMPLES)}")
        return sid

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if name not in VALID_TOOLS:
            raise KeyError(f"Unknown tool: {name}")
        if arguments is not None and not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")
        args = arguments or {}
        if name == "list_specimens":
            return self._list_specimens()
        if name == "get_alignment_and_drift_audit":
            return self._get_alignment_and_drift(self._validate_sample(args))
        if name == "audit_eds_spectrum":
            return self._audit_eds_spectrum(self._validate_sample(args))
        if name == "inspect_region":
            sid = self._validate_sample(args)
            if "x_um" not in args or "y_um" not in args:
                raise ValueError("inspect_region requires numeric x_um and y_um")
            return self._inspect_region(sid, float(args["x_um"]), float(args["y_um"]))
        if name == "recommend_next_scan":
            sid = self._validate_sample(args)
            q = args.get("query")
            if not isinstance(q, str) or not q.strip():
                raise ValueError("recommend_next_scan requires non-empty string query")
            raw_k = args.get("top_k", 5)
            if isinstance(raw_k, bool) or not isinstance(raw_k, int):
                raise ValueError("top_k must be an integer between 1 and 10")
            if not (1 <= raw_k <= 10):
                raise ValueError("top_k must be between 1 and 10")
            return self._recommend_next_scan(sid, q, raw_k)
        if name == "verify_scientific_claim":
            # "any" = specimen unknown: the verifier evaluates the union of every specimen's rules.
            sid = "any" if args.get("sample_id") == "any" else self._validate_sample(args)
            cl = args.get("claim")
            if not isinstance(cl, str):
                raise ValueError("verify_scientific_claim requires string claim")
            return verify_scientific_claim(sid, cl)
        if name == "query_valency_literature":
            sid = self._validate_sample(args)
            raw_lim = args.get("limit", 3)
            if isinstance(raw_lim, bool) or not isinstance(raw_lim, int):
                raise ValueError("limit must be an integer between 1 and 6")
            if not (1 <= raw_lim <= 6):
                raise ValueError("limit must be between 1 and 6")
            return self._query_valency(sid, str(args.get("query", "")), raw_lim, bool(args.get("live", False)))
        raise KeyError(f"Unknown tool: {name}")

    def _list_specimens(self) -> Dict[str, Any]:
        specimens = {}
        for sid, info in self.report.get("specimens", {}).items():
            specimens[sid] = {
                "width_um": info.get("width_um"),
                "height_um": info.get("height_um"),
                "pixel_size_um": info.get("pixel_size_um"),
                "channel_status": info.get("channel_status", {}),
                "refusals": info.get("refusals", []),
            }
        return {"specimens": specimens}

    def _get_alignment_and_drift(self, sample_id: str) -> Dict[str, Any]:
        base = "polymer" if sample_id.startswith("polymer") else sample_id
        alns = [
            a
            for a in self.report.get("alignments", [])
            if a.get("sample_id") == sample_id or (sample_id.startswith("polymer") and a.get("sample_id") == sample_id)
        ]
        drift = self.report.get("nonrigid_drift", {}).get(sample_id)
        bsd = self.report.get("bsd_audit", {}).get(sample_id)
        return {
            "sample_id": sample_id,
            "alignments": alns,
            "nonrigid_drift": drift,
            "drift_summary": _drift_summary(drift),
            "bsd_audit_summary": {
                "has_bsd": bsd.get("has_bsd") if bsd else False,
                "slope_r2_nominal_trace": bsd.get("slope_r2_nominal_trace") if bsd else None,
                "slope_r2_aligned_trace": bsd.get("slope_r2_aligned_trace") if bsd else None,
                "slope_r2_aligned_trace_is_in_sample": bsd.get("slope_r2_aligned_trace_is_in_sample") if bsd else None,
                "slope_r2_crossfit_trace": bsd.get("slope_r2_crossfit_trace") if bsd else None,
                "afm_hysteresis_floor_rmse_nm": bsd.get("afm_hysteresis_floor_rmse_nm") if bsd else None,
                "full_band": ((bsd.get("frequency_bands") or {}).get("full_band")) if bsd else None,
                "frequency_bands": bsd.get("frequency_bands") if bsd else None,
                "error_budget": bsd.get("error_budget") if bsd else None,
                "honest_verdict": bsd.get("honest_verdict") if bsd else f"No BSD audit for {base}",
            },
        }

    def _audit_eds_spectrum(self, sample_id: str) -> Dict[str, Any]:
        spec = self.report.get("spectral_audits", {}).get(sample_id)
        if spec is None:
            if sample_id == "polymer_broad":
                spec = self.report.get("spectral_audits", {}).get("polymer_fine")
                note = "Raw 2048-ch EDS cube was acquired on polymer_fine (same PS/LDPE on Si wafer specimen)."
            elif sample_id == "wire":
                return {
                    "sample_id": "wire",
                    "has_raw_cube": False,
                    "note": "Wire provides pre-exported Cu/Nb/Sn/Ta (60 um) and Cu/Nb/Sn/Si/O/Al/C/N (700 um) float32 intensity maps without a raw 2048-ch cube. Values are uncalibrated normalized intensities [0, 1], not wt%/at%.",
                    "microstructure": self.report.get("microstructure", {}).get("wire"),
                }
            else:
                return {"sample_id": sample_id, "has_raw_cube": False}
        else:
            note = "Verified directly from raw 90x90x2048 FusionScope spectral cube."
        return {
            "sample_id": sample_id,
            "has_raw_cube": True,
            "note": note,
            "eds_summary": {
                "confirmed_elements": spec.get("confirmed_elements", []),
                "trace_elements": spec.get("trace_elements", []),
                "fit_reduced_chi2": spec.get("fit_reduced_chi2"),
                "lines": [
                    {
                        "line_id": ln.get("line_id"),
                        "element": ln.get("element"),
                        "fit_status": ln.get("fit_status"),
                        "fit_net_counts": ln.get("fit_net_counts"),
                        "fit_sigma": ln.get("fit_sigma"),
                        "fit_significance": ln.get("fit_significance"),
                    }
                    for ln in spec.get("lines", [])
                ],
            },
            "spectral_audit": spec,
        }


    def _inspect_region(self, sample_id: str, x_um: float, y_um: float) -> Dict[str, Any]:
        spec = self.report.get("specimens", {}).get(sample_id, {})
        feats = self.report.get("features", {}).get(sample_id, [])
        tiles = self.report.get("tile_tables", {}).get(sample_id, [])
        nearest_feat = None
        if feats:
            nearest_feat = min(
                feats,
                key=lambda f: (float(f["centroid_x_um"]) - x_um) ** 2 + (float(f["centroid_y_um"]) - y_um) ** 2,
            )
        nearest_tile = None
        if tiles:
            nearest_tile = min(
                tiles,
                key=lambda t: (float(t["center_x_um"]) - x_um) ** 2 + (float(t["center_y_um"]) - y_um) ** 2,
            )
        w_um = float(spec.get("width_um", 100.0))
        h_um = float(spec.get("height_um", 100.0))
        in_bounds = (0.0 <= x_um <= w_um) and (0.0 <= y_um <= h_um)
        return {
            "sample_id": sample_id,
            "query_coord_um": {"x_um": round(x_um, 2), "y_um": round(y_um, 2)},
            "in_fov_bounds": in_bounds,
            "fov_um": [w_um, h_um],
            "nearest_tile": nearest_tile,
            "nearest_attributed_feature": nearest_feat,
            "active_refusals": spec.get("refusals", []),
        }

    def _recommend_next_scan(self, sample_id: str, query: str, top_k: int = 5) -> Dict[str, Any]:
        claim_guardrail = verify_scientific_claim(sample_id, query)
        refused = claim_guardrail["verdict"] == "REFUSED"
        tiles = self.report.get("tile_tables", {}).get(sample_id, [])
        recs = [] if refused else (_score_tiles_for_query(sample_id, tiles, query, top_k=top_k) if tiles else [])
        budget = self.report.get("budget_curves", {}).get(sample_id, {})
        spec = self.report.get("specimens", {}).get(sample_id, {})
        return {
            "sample_id": sample_id,
            "query": query,
            "refused": refused,
            "claim_guardrail": claim_guardrail,
            "recommendations": recs,
            "acquisition_time_model": budget.get("acquisition_time_model"),
            "active_refusals": spec.get("refusals", []),
        }

    def _query_valency(self, sample_id: str, query: str, limit: int = 3, live: bool = False) -> Dict[str, Any]:
        lit_key = "polymer" if sample_id.startswith("polymer") else sample_id
        if live:
            tok = load_token_from_env()
            if tok:
                try:
                    client = ValencyMCPClient(token=tok)
                    client.initialize()
                    q_eff = query.strip() or f"{lit_key} correlative SEM AFM EDS microscopy"
                    papers = client.search_literature(q_eff, limit=limit)
                    if papers:
                        return {"source": "live_valency_mcp", "sample_id": sample_id, "query": q_eff, "papers": papers[:limit]}
                except Exception as exc:
                    cached = get_literature_citations(lit_key)[:limit]
                    return {"source": "cached_valency_fallback", "warning": str(exc), "sample_id": sample_id, "papers": cached}
        cached = get_literature_citations(lit_key)[:limit]
        return {"source": "cached_valency_mcp", "sample_id": sample_id, "papers": cached}


def handle_jsonrpc_message(
    msg: Any,
    runtime: CorrelateSafeToolRuntime,
) -> Optional[Dict[str, Any]]:
    """Process a single MCP JSON-RPC 2.0 request and return the response dict (or None for notifications)."""
    if not isinstance(msg, dict):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request: expected JSON object"}}

    method = msg.get("method")
    has_id = "id" in msg
    req_id = msg.get("id")
    raw_params = msg.get("params")

    if not isinstance(method, str):
        if not has_id:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32600, "message": "Invalid Request: missing string method"}}

    # Per JSON-RPC 2.0, notifications (messages with no 'id') MUST NOT receive a response
    if not has_id:
        return None

    if raw_params is not None and not isinstance(raw_params, dict):
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Invalid params: expected object"}}
    params: Dict[str, Any] = raw_params or {}

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "initialize":
        req_ver = params.get("protocolVersion")
        chosen_ver = req_ver if (isinstance(req_ver, str) and req_ver in SUPPORTED_PROTOCOLS) else PROTOCOL_VERSION
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": chosen_ver,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_SCHEMAS}}
    if method == "tools/call":
        tname = params.get("name")
        targs = params.get("arguments")
        if not isinstance(tname, str) or tname not in VALID_TOOLS:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown tool: {tname!r}"}}
        if targs is not None and not isinstance(targs, dict):
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Tool arguments must be an object"}}
        try:
            res = runtime.call_tool(tname, targs or {})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, indent=2)}],
                    "structuredContent": res,
                    "isError": False,
                },
            }
        except (ValueError, TypeError, KeyError) as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Invalid tool params: {exc}"}}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Tool execution error ({tname}): {exc}"}],
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio(report_path: Optional[Path] = None) -> None:
    """Run the MCP JSON-RPC 2.0 server over stdin/stdout (newline-delimited JSON)."""
    runtime = CorrelateSafeToolRuntime(report_path=report_path)
    stream = sys.stdin.buffer if hasattr(sys.stdin, "buffer") else sys.stdin
    for raw_line in stream:
        if isinstance(raw_line, (bytes, bytearray)):
            try:
                s = raw_line.decode("utf-8").strip()
            except UnicodeDecodeError as exc:
                err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Invalid UTF-8 input: {exc}"}}
                sys.stdout.write(json.dumps(err) + "\n")
                sys.stdout.flush()
                continue
        else:
            s = raw_line.strip()
        if not s:
            continue
        try:
            msg = json.loads(s)
        except (json.JSONDecodeError, RecursionError) as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue
        try:
            if isinstance(msg, list):
                if len(msg) == 0:
                    err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request: empty batch"}}
                    sys.stdout.write(json.dumps(err) + "\n")
                    sys.stdout.flush()
                    continue
                resps = [r for r in (handle_jsonrpc_message(item, runtime) for item in msg) if r is not None]
                if resps:
                    sys.stdout.write(json.dumps(resps) + "\n")
                    sys.stdout.flush()
            else:
                resp = handle_jsonrpc_message(msg, runtime)
                if resp is not None:
                    sys.stdout.write(json.dumps(resp) + "\n")
                    sys.stdout.flush()
        except Exception as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32603, "message": f"Internal error: {exc}"}}
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
