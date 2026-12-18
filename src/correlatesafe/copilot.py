"""Milestone 3 — Multi-Turn Tool-Using CorrelateSafe Microscope Copilot.

Drives CorrelateSafe's 7 MCP tools (`CorrelateSafeToolRuntime`) across multi-turn
scientist conversations with:
  - Automatic specimen & coordinate resolution (with stateful multi-turn memory)
  - Mandatory deterministic *Rakshak-Edge* claim gating on BOTH the incoming
    prompt and every outgoing response sentence
  - Full structured tool-call audit trace (tool name, arguments, outputs)
  - Live or cached Valency MCP peer-reviewed DOI grounding
  - Optional Anthropic Claude native tool-use loop (`use_claude=True` when
    `ANTHROPIC_API_KEY` is set) with deterministic offline fallback
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .attribution import normalize_claim_text, verify_scientific_claim
from .mcp_server import TOOL_SCHEMAS, CorrelateSafeToolRuntime


@dataclass
class CopilotTurn:
    turn_index: int
    user_query: str
    resolved_sample: str
    guardrail_verdict: str  # SUPPORTED_BY_POLICY | REFUSED
    refusal_reasons: List[str]
    tool_calls: List[Dict[str, Any]]
    recommended_coords_um: List[Tuple[float, float]]
    citations: List[Dict[str, str]]
    answer_text: str
    used_claude: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "user_query": self.user_query,
            "resolved_sample": self.resolved_sample,
            "guardrail_verdict": self.guardrail_verdict,
            "refusal_reasons": self.refusal_reasons,
            "tool_calls": [{"name": t["name"], "arguments": t["arguments"]} for t in self.tool_calls],
            "recommended_coords_um": [[round(x, 2), round(y, 2)] for x, y in self.recommended_coords_um],
            "citations": self.citations,
            "answer_text": self.answer_text,
            "used_claude": self.used_claude,
        }


def _has_word(low: str, words: Tuple[str, ...]) -> bool:
    """Whole-word match, so short tokens like "tin" do not fire inside other words."""
    return any(re.search(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", low) for w in words)


def _infer_sample_id(query: str, default_sample: str = "*") -> str:
    """Return the specimen named by the query, or `default_sample` ("*" = unknown) when no keyword matches."""
    low = normalize_claim_text(query)
    if any(k in low for k in ("polymer broad", "polymer_broad", "broad area", "broad polymer", "34 um")):
        return "polymer_broad"
    if any(
        k in low
        for k in (
            "polymer fine", "polymer_fine", "fine area", "ldpe", "ps ", "polymer", "fire",
            "stiffness", "adhesion", "z13_al", "al-rich", "al rich", "al2o3", "1.49 kev",
            "xenon", "7.5 kv", "7.5kv", "young", "modulus", "gpa", "gigapascal", "kn/mm",
        )
    ) or _has_word(low, ("alumina", "sapphire", "element 13")):
        return "polymer_fine"
    if any(
        k in low
        for k in (
            "wire", "nb3sn", "a15", "filament", "tantalum", "ta barrier", "afm60",
            "700 um", "wire11", "wire10", "superconduct", "jc", "j_c", "60-micron", "60 micron",
        )
    ) or _has_word(low, ("niobium", "tin", "nb3sn", "micron")):
        return "wire"
    if any(k in low for k in ("brass", "cu-rich", "cu rich", "zn-rich", "zn rich", "alpha", "beta", "scratch", "copper", "zinc")):
        return "brass"
    return default_sample


def _extract_coords_um(query: str) -> Optional[Tuple[float, float]]:
    m = re.search(r"\(\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\)", query)
    if m:
        return float(m.group(1)), float(m.group(2))
    m2 = re.search(r"x\s*=\s*([0-9]+(?:\.[0-9]+)?).*?y\s*=\s*([0-9]+(?:\.[0-9]+)?)", query.lower())
    if m2:
        return float(m2.group(1)), float(m2.group(2))
    return None


class CorrelateSafeCopilot:
    """Stateful multi-turn correlative microscopy copilot backed by MCP tools."""

    def __init__(
        self,
        runtime: CorrelateSafeToolRuntime,
        default_sample: str = "brass",
        live_valency: bool = False,
        use_claude: bool = False,
    ):
        self.runtime = runtime
        self.active_sample = default_sample
        self.live_valency = live_valency
        self.use_claude = use_claude
        self.history: List[CopilotTurn] = []
        self.last_coords_um: Optional[Tuple[float, float]] = None

    def _invoke(self, trace: List[Dict[str, Any]], name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        out = self.runtime.call_tool(name, arguments)
        trace.append({"name": name, "arguments": arguments, "output": out})
        return out

    def ask(self, query: str, sample_id: Optional[str] = None) -> CopilotTurn:
        guess = sample_id or _infer_sample_id(query, default_sample="*")
        if guess != "*":
            self.active_sample = guess
        # Tools need a concrete specimen: an unknown query keeps the previous one (or brass).
        # The verdict below uses the union of all rules when the specimen is unknown.
        sid = guess if guess != "*" else (self.active_sample or "brass")
        low = query.lower()
        trace: List[Dict[str, Any]] = []

        # 1. Always run deterministic claim verifier first
        chk = self._invoke(trace, "verify_scientific_claim", {"sample_id": guess if guess != "*" else "any", "claim": query})
        verdict = str(chk["verdict"])
        violations = list(chk["violations"])

        coords_req = _extract_coords_um(query)
        need_align = any(k in low for k in ("align", "shift", "drift", "piezo", "bsd", "height", "poisson", "frankot", "hysteresis", "afm60", "700", "survey", "uncertainty", "error"))
        need_eds = any(k in low for k in ("eds", "spectr", "element", "cube", "peak", "si ka", "cu/zn", "aluminum", "xenon", "z13", "fluorine", "point spectrum"))
        need_plan = any(k in low for k in ("recommend", "measure", "next", "where", "find", "locate", "target", "scan", "roughness", "boundary", "filament", "domain", "barrier", "budget", "time"))
        need_inspect = coords_req is not None or any(k in low for k in ("inspect", "what is at", "this spot", "that coordinate", "there"))

        if not (need_align or need_eds or need_plan or need_inspect):
            need_plan = True

        aln_out = self._invoke(trace, "get_alignment_and_drift_audit", {"sample_id": sid}) if need_align else None
        eds_out = self._invoke(trace, "audit_eds_spectrum", {"sample_id": sid}) if need_eds else None

        inspect_out = None
        if need_inspect:
            cx, cy = coords_req or self.last_coords_um or (10.0, 10.0)
            inspect_out = self._invoke(trace, "inspect_region", {"sample_id": sid, "x_um": cx, "y_um": cy})
            self.last_coords_um = (cx, cy)

        plan_out = None
        rec_coords: List[Tuple[float, float]] = []
        if need_plan and verdict != "REFUSED":
            plan_out = self._invoke(trace, "recommend_next_scan", {"sample_id": sid, "query": query, "top_k": 5})
            recs = plan_out.get("recommendations", [])
            rec_coords = [(float(r["center_x_um"]), float(r["center_y_um"])) for r in recs]
            if rec_coords:
                self.last_coords_um = rec_coords[0]

        citations: List[Dict[str, str]] = []
        if verdict != "REFUSED":
            val_out = self._invoke(
                trace,
                "query_valency_literature",
                {"sample_id": sid, "query": query, "limit": 2, "live": self.live_valency},
            )
            citations = list(val_out.get("papers", []))

        # Assemble strictly grounded deterministic answer
        lines: List[str] = [f"[{sid}] Guardrail verdict: {verdict}."]
        if verdict == "REFUSED":
            for v in violations:
                lines.append(v)
            lines.append(
                "Safe alternative: ask for relative channel contrast (e.g., provisional relative FIRE stiffness, "
                "relative Cu/Zn ratio, or verified aligned stage coordinates) rather than unsupported quantities."
            )
        else:
            if aln_out is not None:
                alns = aln_out.get("alignments", [])
                if alns:
                    a0 = alns[0]
                    lines.append(
                        f"Alignment ({a0['pair_name']}): accepted={a0['accepted']}, shift={a0['shift_total_um']} um "
                        f"({a0['metric_name']}: {a0['score_nominal']} -> {a0['score_aligned']})."
                    )
                dr = aln_out.get("nonrigid_drift")
                if dr:
                    lines.append(f"Slow-scan AFM drift audit: {dr['verdict']}")
                bsd = aln_out.get("bsd_audit_summary")
                if bsd and bsd.get("has_bsd"):
                    lines.append(f"4Q-BSD physics audit: {bsd['honest_verdict']}")
            if eds_out is not None:
                if eds_out.get("has_raw_cube") and eds_out.get("spectral_audit"):
                    sa = eds_out["spectral_audit"]
                    confirmed = sa.get("confirmed_elements") or [
                        e["element"] for e in sa.get("lines", []) if e.get("status") == "CONFIRMED"
                    ]
                    alerts = sa.get("alerts") or []
                    rt_val = sa.get("real_time_s")
                    rt_str = f"{rt_val:.0f} s" if rt_val is not None else "time N/A"
                    lines.append(
                        f"Raw EDS cube ({int(sa['total_counts']):,} cts, {rt_str}): "
                        f"confirmed elements = {', '.join(confirmed) if confirmed else 'none'}; "
                        f"alerts = {' | '.join(alerts) if alerts else 'none'}."
                    )
                else:
                    lines.append(str(eds_out.get("note", "No raw EDS cube for this specimen.")))
            if inspect_out is not None:
                nf = inspect_out.get("nearest_attributed_feature")
                if nf:
                    lines.append(
                        f"Nearest feature to ({inspect_out['query_coord_um']['x_um']}, {inspect_out['query_coord_um']['y_um']}) um: "
                        f"{nf['evidence_summary']}"
                    )
            if plan_out is not None:
                recs = plan_out.get("recommendations", [])[:3]
                if recs:
                    lines.append("Top recommended FusionScope follow-up targets:")
                    for r in recs:
                        lines.append(
                            f"  #{r['rank']} ({r['center_x_um']}, {r['center_y_um']}) um [{r['box_width_um']}x{r['box_height_um']} um] "
                            f"-> {r['recommended_modality']} | {r['rationale']}"
                        )
            if citations:
                c_str = "; ".join(f"{c.get('id', 'VALENCY')}: {c.get('title', '')[:70]}" for c in citations[:2])
                lines.append(f"Valency MCP literature grounding: {c_str}.")

        answer = "\n".join(lines)
        used_claude = False

        # Optional live Anthropic Claude tool-use refinement (strictly sentence-verified!)
        if self.use_claude and os.environ.get("ANTHROPIC_API_KEY") and verdict != "REFUSED":
            claude_ans = self._refine_with_claude(sid, query, answer)
            if claude_ans:
                answer = claude_ans
                used_claude = True

        turn = CopilotTurn(
            turn_index=len(self.history) + 1,
            user_query=query,
            resolved_sample=sid,
            guardrail_verdict=verdict,
            refusal_reasons=violations,
            tool_calls=trace,
            recommended_coords_um=rec_coords,
            citations=citations,
            answer_text=answer,
            used_claude=used_claude,
        )
        self.history.append(turn)
        return turn

    def _refine_with_claude(self, sample_id: str, query: str, grounded_draft: str) -> Optional[str]:
        try:
            import anthropic

            client = anthropic.Anthropic()
            msg = client.messages.create(
                model="claude-sonnet-4-5",
                max_tokens=450,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Rewrite the verified microscopy tool output below into a concise 4-6 sentence "
                            "scientist briefing. Keep all numbers, coordinates, and caveats exact. "
                            "NEVER introduce uncalibrated units (GPa, wt%, Jc) or unconfirmed elements.\n\n"
                            f"QUERY: {query}\n\nVERIFIED TOOL OUTPUT:\n{grounded_draft}"
                        ),
                    }
                ],
            )
            raw = msg.content[0].text
            kept = []
            for sent in raw.replace("\n", " ").split(". "):
                if verify_scientific_claim(sample_id, sent)["verdict"] != "REFUSED":
                    kept.append(sent)
            return ". ".join(kept) if kept else None
        except Exception:
            return None
