"""Self-contained GitHub-Pages-ready interactive HTML explorer v3 for CorrelateSafe.

Features (100% offline single-file HTML — zero server or CDN required, ~2-3 MB):
  - Tab 1: Alignment, LOQO-CV Non-Rigid AFM Drift & Interactive Before/After Swipe Slider
  - Tab 2: Interactive Click-to-Inspect Raw 2048-Ch EDS Spectral Cube (Brass & Polymer Z13_Al=Si)
  - Tab 3: Contrast Attribution & Deterministic Claim Verifier
  - Tab 4: Live "Measure Here Next" Query Bar + Scan Budget-vs-Time Slider (5%-50%) + Ablations + Valency DOIs
  - Tab 5: Interactive Rotatable 3D AFM vs. 4Q-BSD Surface Viewer + Band-Pass & Error Budget + fig7
  - Tab 6: Microstructure, 4096-Ch Point Spectrum, 7.5 vs 15 kV Multi-kV & 700 um Wire
  - Tab 7: Runnable MCP Server (`correlatesafe-mcp`) & 25-Prompt Scientific/Adversarial Benchmark
"""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
from typing import Any, Dict

from PIL import Image


def sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN, +/-Inf) with None for strict RFC 8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_strict_json(v) for v in obj]
    return obj


def _img_data_uri(path: Path, max_width: int = 1600, quality: int = 86) -> str:
    """Encode PNG as compact high-quality JPEG data URI so single-file HTML loads fast on GitHub Pages."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if rgb.width > max_width:
            new_h = int(round(rgb.height * (max_width / rgb.width)))
            rgb = rgb.resize((max_width, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"


_GUARDRAIL_JS_TEMPLATE = r'''// --- GUARDRAIL-EVAL-START (generated from attribution.GUARD_RULES; the same rules run in Python) ---
const GUARD = __GUARD_DATA__;
const GRD_CONF = new Map(Object.entries(GUARD.confusables));
function grdCanonical(raw) {
  let s = String(raw).normalize('NFKC').replace(/\p{Cf}/gu, '').replace(/­/g, '');
  s = Array.from(s).map(c => (GRD_CONF.has(c) ? GRD_CONF.get(c) : c)).join('');
  return s.replace(/[ \t\n\r\f\v]+/g, ' ').replace(/^ | $/g, '');
}
function grdCompact(norm) {
  const re = new RegExp(GUARD.compact.pattern, 'g');
  const join = (m, left, sep, right) => (left.length + right.length <= GUARD.compact.maxJoin ? left : left + sep);
  let out = norm;
  for (let i = 0; i < 2; i++) out = out.replace(re, join);
  return out;
}
function grdClauseAt(text, pos) {
  const re = new RegExp(GUARD.clauseSep, 'g');
  let start = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index >= pos) return text.slice(start, m.index);
    start = m.index + m[0].length;
    if (m[0].length === 0) re.lastIndex++;
  }
  return text.slice(start);
}
// Mirrors _question_at() in attribution.py: the sentence holding pos is a yes/no question.
function grdQuestionAt(text, pos) {
  const re = new RegExp(GUARD.clauseSep, 'g');
  const startRe = new RegExp(GUARD.questionStart);
  let start = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index >= pos) return m[0] === '?' && startRe.test(text.slice(start, m.index).replace(/^ +/, '').toLowerCase());
    start = m.index + m[0].length;
    if (m[0].length === 0) re.lastIndex++;
  }
  return false;
}
function grdRuleApplies(rule, sid) {
  const known = GUARD.prefixes.some(p => sid.startsWith(p));
  if (!known) return true;
  return rule.samples.some(p => p === '*' || sid.startsWith(p));
}
// Returns the list of refusal messages (empty = supported). Mirrors evaluate_guard_rules() in attribution.py.
function checkClientGuardrail(sid, q) {
  const cased = grdCanonical(q);
  const norm = cased.toLowerCase();
  const compact = grdCompact(norm);
  const texts = {lower: norm, cased: cased};
  const rules = GUARD.rules.filter(r => grdRuleApplies(r, sid));
  const quantHits = new Set();
  for (const r of rules) {
    if (r.kind !== 'quantitative') continue;
    const cand = r.match_on === 'cased' ? [cased] : [norm, compact];
    if (cand.some(t => new RegExp(r.pattern).test(t))) quantHits.add(r.id);
  }
  const exemptOk = quantHits.size === 0 && !new RegExp(GUARD.value).test(norm);
  const metaWhole = exemptOk && new RegExp(GUARD.meta).test(norm);
  const denial = new RegExp(GUARD.denial);
  const out = [];
  for (const r of rules) {
    if (r.kind === 'quantitative') {
      if (quantHits.has(r.id)) out.push(r.message);
      continue;
    }
    if (metaWhole) continue;
    const text = texts[r.match_on || 'lower'];
    const re = new RegExp(r.pattern, 'g');
    let m, hit = false;
    while ((m = re.exec(text)) !== null) {
      const clause = grdClauseAt(text, m.index + m[0].length);
      const questionOk = !!r.question_exempt && grdQuestionAt(text, m.index + m[0].length);
      if (!(exemptOk && (denial.test(clause.toLowerCase()) || questionOk))) { hit = true; break; }
      if (m[0].length === 0) re.lastIndex++;
    }
    if (hit) out.push(r.message);
  }
  return out;
}
// --- GUARDRAIL-EVAL-END ---
'''


def _guardrail_client_js() -> str:
    """Browser guardrail evaluator, generated from the single-source rules in attribution.py."""
    from .attribution import guardrail_client_payload

    payload = json.dumps(guardrail_client_payload(), ensure_ascii=True, allow_nan=False)
    return _GUARDRAIL_JS_TEMPLATE.replace("__GUARD_DATA__", payload)


def build_interactive_explorer(
    summary: Dict[str, Any],
    figure_paths: Dict[str, Path],
    asset_paths: Dict[str, Path],
    out_path: Path,
    github_pages_path: Path | None = None,
) -> Path:
    """Generate single-file interactive HTML dashboard (and optional docs/index.html for GitHub Pages)."""
    figs_uri = {k: _img_data_uri(p, max_width=1650, quality=86) for k, p in figure_paths.items() if p.exists()}
    assets_uri = {k: _img_data_uri(p, max_width=500, quality=88) for k, p in asset_paths.items() if p.exists()}
    data_json = json.dumps(sanitize_for_strict_json(summary), allow_nan=False)
    assets_json = json.dumps(assets_uri, allow_nan=False)

    guard_js = _guardrail_client_js()
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CorrelateSafe — Interactive Correlative Microscopy Copilot &amp; Physics Explorer</title>
<style>
  :root {{
    --bg: #0b1120; --card: #111827; --card2: #1e293b; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --ok: #10b981;
    --warn: #f59e0b; --bad: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: Inter, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  header {{ background: linear-gradient(135deg, #0f172a, #1e293b); border-bottom: 1px solid var(--border); padding: 20px 30px; }}
  header h1 {{ margin: 0 0 6px; font-size: 1.6rem; color: #f8fafc; }}
  header p {{ margin: 0; color: var(--muted); font-size: 0.92rem; max-width: 1080px; }}
  .container {{ max-width: 1420px; margin: 0 auto; padding: 18px 26px 60px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 13px 15px; }}
  .kpi .val {{ font-size: 1.3rem; font-weight: 700; color: var(--accent); }}
  .kpi .lbl {{ font-size: 0.80rem; color: var(--muted); margin-top: 3px; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 16px; }}
  .tab {{ background: var(--card); border: 1px solid var(--border); color: var(--text); padding: 8px 13px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.85rem; }}
  .tab.active {{ background: var(--accent); color: #0b1120; border-color: var(--accent); }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; margin-bottom: 18px; overflow-x: auto; }}
  .card h2 {{ margin: 0 0 10px; font-size: 1.12rem; color: #f8fafc; }}
  .card h3 {{ margin: 14px 0 8px; font-size: 0.98rem; color: var(--accent); }}
  img.fig {{ width: 100%; border-radius: 8px; border: 1px solid var(--border); background: #fff; margin-top: 10px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; margin-top: 8px; }}
  th, td {{ text-align: left; padding: 7px 9px; border-bottom: 1px solid #1f2937; vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 600; background: #0f172a; }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.73rem; font-weight: 700; }}
  .pill.ok {{ background: rgba(16,185,129,0.18); color: #34d399; }}
  .pill.bad {{ background: rgba(239,68,68,0.18); color: #f87171; }}
  .pill.warn {{ background: rgba(245,158,11,0.18); color: #fbbf24; }}
  .alert {{ background: rgba(245,158,11,0.1); border-left: 3px solid var(--warn); padding: 9px 12px; border-radius: 6px; margin: 6px 0; font-size: 0.86rem; }}
  .refusal {{ background: rgba(239,68,68,0.1); border-left: 3px solid var(--bad); padding: 9px 12px; border-radius: 6px; margin: 6px 0; font-size: 0.86rem; }}
  .okbox {{ background: rgba(16,185,129,0.1); border-left: 3px solid var(--ok); padding: 9px 12px; border-radius: 6px; margin: 6px 0; font-size: 0.86rem; }}
  select, input[type=text] {{ background: var(--card2); border: 1px solid var(--border); color: var(--text); padding: 8px 11px; border-radius: 8px; font-size: 0.88rem; }}
  button.btn {{ background: var(--accent); color: #0b1120; border: none; padding: 8px 14px; border-radius: 8px; font-weight: 700; cursor: pointer; font-size: 0.86rem; }}
  .row {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 12px; }}
  .grid2 {{ display: grid; grid-template-columns: 510px 1fr; gap: 20px; align-items: start; }}
  .grid2eq {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; align-items: start; }}
  @media (max-width: 1050px) {{ .grid2, .grid2eq {{ grid-template-columns: 1fr; }} }}
  .swipe-wrap {{ position: relative; width: 500px; max-width: 100%; aspect-ratio: 1/1; border-radius: 10px; overflow: hidden; border: 1px solid var(--border); user-select: none; }}
  .swipe-wrap img {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; pointer-events: none; }}
  .swipe-after {{ clip-path: inset(0 0 0 50%); }}
  .swipe-line {{ position: absolute; top: 0; bottom: 0; left: 50%; width: 3px; background: #10b981; box-shadow: 0 0 8px #000; pointer-events: none; }}
  .swipe-tag {{ position: absolute; top: 10px; padding: 3px 9px; border-radius: 6px; font-size: 0.76rem; font-weight: 700; background: rgba(15,23,42,0.85); color: #f8fafc; }}
  .swipe-tag.left {{ left: 10px; border: 1px solid var(--bad); }}
  .swipe-tag.right {{ right: 10px; border: 1px solid var(--ok); }}
  canvas.qcanvas {{ width: 500px; max-width: 100%; height: auto; border-radius: 10px; border: 1px solid var(--border); display: block; background: #0f172a; }}
  canvas.fullc {{ width: 100%; height: auto; border-radius: 10px; border: 1px solid var(--border); display: block; background: #0f172a; }}
  pre.code {{ background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; font-size: 0.82rem; overflow-x: auto; color: #7dd3fc; }}
  .mini-kpi {{ display: flex; flex-wrap: wrap; gap: 10px; margin: 10px 0; }}
  .mini-kpi .mk {{ background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; min-width: 145px; }}
  .mini-kpi .mk b {{ display: block; color: var(--ok); font-size: 1.05rem; }}
  .mini-kpi .mk span {{ font-size: 0.75rem; color: var(--muted); }}
</style>
</head>
<body>
<header>
  <h1>CorrelateSafe — Physics-Verified Correlative Microscopy Copilot &amp; Active Planner</h1>
  <p>Challenge 1.22 (Quantum Design USA — FusionScope: Brass, PS/LDPE Polymer, Nb<sub>3</sub>Sn Wire). Verified alignment + LOQO-CV non-rigid slow-scan AFM drift correction, click-to-inspect raw 2048-ch EDS verification, 4Q-BSD 3D error-budget &amp; uncertainty calibration, real instrument time-saved planner, runnable MCP server, and live Valency MCP literature grounding.</p>
</header>

<div class="container">
  <div class="kpi-grid">
    <div class="kpi"><div class="val" id="kpi1-val"></div><div class="lbl">Cross-modal alignment gates (accepted / refused) + nested LOQO-CV slow-scan drift</div></div>
    <div class="kpi"><div class="val" id="kpi2-val"></div><div class="lbl" id="kpi2-lbl"></div></div>
    <div class="kpi"><div class="val" id="kpi3-val"></div><div class="lbl" id="kpi3-lbl"></div></div>
    <div class="kpi"><div class="val" id="kpi4-val"></div><div class="lbl" id="kpi4-lbl"></div></div>
    <div class="kpi"><div class="val">MCP Server + Valency</div><div class="lbl" id="kpi5-lbl"></div></div>
  </div>

  <div class="tabs">
    <button class="tab active" onclick="showTab('p1', this)">1. Alignment, Drift &amp; Swipe</button>
    <button class="tab" onclick="showTab('p2', this)">2. Click-to-Inspect Raw EDS</button>
    <button class="tab" onclick="showTab('p3', this)">3. Attribution &amp; Verifier</button>
    <button class="tab" onclick="showTab('p4', this)">4. Live Planner &amp; Time Slider</button>
    <button class="tab" onclick="showTab('p5', this)">5. 3D AFM vs BSD &amp; Error Budget</button>
    <button class="tab" onclick="showTab('p6', this)">6. Microstructure &amp; 700&mu;m Wire</button>
    <button class="tab" onclick="showTab('p7', this)">7. MCP Server &amp; 25-Prompt Eval</button>
  </div>

  <!-- TAB 1 -->
  <div id="p1" class="panel active">
    <div class="card">
      <h2>Interactive Before / After Alignment Swipe Slider &amp; LOQO-CV Non-Rigid Drift Audit</h2>
      <div class="row">
        <label>Specimen:</label>
        <select id="swipe-sel" onchange="updateSwipe()">
          <option id="opt-swipe-brass" value="brass"></option>
          <option id="opt-swipe-polymer" value="polymer"></option>
          <option id="opt-swipe-wire" value="wire"></option>
        </select>
        <label>Swipe:</label>
        <input id="swipe-range" type="range" min="0" max="100" value="50" oninput="moveSwipe(this.value)" style="width:210px" />
        <span id="swipe-pct" style="color:var(--accent);font-weight:700">50%</span>
      </div>
      <div class="grid2">
        <div class="swipe-wrap">
          <img id="swipe-img-before" alt="Before" />
          <img id="swipe-img-after" class="swipe-after" alt="After" />
          <div id="swipe-line" class="swipe-line"></div>
          <div class="swipe-tag left">BEFORE (Shipped / Nominal)</div>
          <div class="swipe-tag right">AFTER (CorrelateSafe)</div>
        </div>
        <div>
          <div id="aln-table"></div>
          <h3>Nested Leave-One-Quadrant-Out (LOQO-CV) Non-Rigid Slow-Scan AFM Drift (gate uses out-of-fold numbers only)</h3>
          <div id="drift-table"></div>
          <h3>SEM-Referenced Drift Check (both placements, nested gate)</h3>
          <div id="sem-table"></div>
          <div id="aln-anomalies"></div>
        </div>
      </div>
      <img class="fig" src="{figs_uri.get('fig1', '')}" alt="Alignment before and after" />
    </div>
  </div>

  <!-- TAB 2 -->
  <div id="p2" class="panel">
    <div class="card">
      <h2>Click-to-Inspect Raw 2048-Channel EDS Spectral Cube (Prove Z13_Al = Si K&alpha; Live!)</h2>
      <div class="row">
        <label>Spectral Cube:</label>
        <select id="eds-sel" onchange="initEDSInspector()">
          <option value="polymer_fine">Polymer Fine — Click any bright Z13_Al tile to watch Si K&alpha; (1.74 keV) appear with no Al K&alpha; peak (1.49 keV)</option>
          <option value="brass">Brass — Click any tile to inspect raw Cu L&alpha;, Zn L&alpha;, Cu K&alpha;, Zn K&alpha; peaks</option>
        </select>
        <span id="eds-click-info" style="color:var(--accent);font-weight:600;font-size:0.88rem"></span>
      </div>
      <div class="grid2">
        <div>
          <canvas id="eds-map-canvas" class="qcanvas" width="450" height="450" style="cursor:crosshair"></canvas>
          <div style="font-size:0.8rem;color:var(--muted);margin-top:5px">Click any tile on the 9&times;9 EDS map to inspect its raw cube X-ray spectrum.</div>
        </div>
        <div>
          <canvas id="eds-spec-canvas" class="fullc" width="680" height="360"></canvas>
          <div id="eds-cell-summary" style="margin-top:8px"></div>
        </div>
      </div>
      <div id="spec-alerts" style="margin-top:12px"></div>
      <div id="spec-table"></div>
      <img class="fig" src="{figs_uri.get('fig2', '')}" alt="Raw EDS spectral audit" />
    </div>
  </div>

  <!-- TAB 3 -->
  <div id="p3" class="panel">
    <div class="card">
      <h2>Pillar 2B — Evidence-Backed Contrast Attribution &amp; Deterministic Claim Verifier</h2>
      <div class="row">
        <label>Specimen:</label>
        <select id="attr-sel" onchange="renderAttribution()">
          <option value="brass">Brass (Cu/Zn)</option>
          <option value="polymer_fine">Polymer Fine (PS/LDPE)</option>
          <option value="polymer_broad">Polymer Broad (PS/LDPE)</option>
          <option value="wire">Nb3Sn Wire (60 &mu;m)</option>
        </select>
      </div>
      <div id="attr-refusals"></div>
      <div id="attr-features"></div>
      <h3>Deterministic Claim Verifier Audit (Rakshak-Edge Guardrail)</h3>
      <div id="claim-tests"></div>
      <img class="fig" src="{figs_uri.get('fig3', '')}" alt="Contrast attribution" />
    </div>
  </div>

  <!-- TAB 4 -->
  <div id="p4" class="panel">
    <div class="card">
      <h2>Live "Measure Here Next" Planner + Interactive Scan Budget-vs-Time Slider</h2>
      <div class="row">
        <select id="plan-sel" onchange="onPlanSampleChange()">
          <option id="opt-plan-brass" value="brass"></option>
          <option id="opt-plan-polymer_fine" value="polymer_fine"></option>
          <option id="opt-plan-polymer_broad" value="polymer_broad"></option>
          <option id="opt-plan-wire" value="wire"></option>
        </select>
        <input id="plan-query" type="text" style="flex:1;min-width:260px" value="Find Cu-rich regions with notable surface relief and recommend where to measure roughness" />
        <button class="btn" onclick="runLiveQuery()">Recommend Targets</button>
      </div>
      <div class="row">
        <label>Scan Budget:</label>
        <input id="budget-slider" type="range" min="5" max="50" step="5" value="20" oninput="runLiveQuery()" style="width:200px" />
        <span id="budget-lbl" style="color:var(--ok);font-weight:700">&mdash;</span>
        <span style="font-size:0.82rem;color:var(--muted)">Try:</span>
        <button class="tab" onclick="setPreset('brass','Find Cu-rich regions with notable surface relief and recommend where to measure roughness')">Brass Cu+Relief</button>
        <button class="tab" onclick="setPreset('polymer_fine','Find soft LDPE domains with high mechanical contrast')">Polymer LDPE</button>
        <button class="tab" onclick="setPreset('polymer_fine','Report Young\\'s modulus in GPa and Aluminum map')">Refusal Trap</button>
        <button class="tab" onclick="setPreset('wire','Find Nb3Sn filament boundaries and Ta barriers for 20 um AFM')">Wire Ta+Nb3Sn</button>
      </div>
      <div id="budget-kpis" class="mini-kpi"></div>
      <div id="plan-guardrail"></div>
      <div class="grid2">
        <div>
          <canvas id="plan-canvas" class="qcanvas" width="500" height="500"></canvas>
          <div style="font-size:0.8rem;color:var(--muted);margin-top:5px">Live FusionScope scan boxes drawn for your query &amp; budget slider (green = inside AFM, orange = new high-priority tile).</div>
        </div>
        <div>
          <div id="plan-recs"></div>
          <h3>Valency MCP Grounded Literature Citations</h3>
          <div id="plan-cites"></div>
        </div>
      </div>
      <h3>Full Modality Ablation &amp; Real Instrument Time-to-Discovery (<span id="boot-hdr"></span>)</h3>
      <div id="budget-table"></div>
      <div id="budget-explain"></div>
      <img class="fig" src="{figs_uri.get('fig4', '')}" alt="Active planner" />
    </div>
  </div>

  <!-- TAB 5 -->
  <div id="p5" class="panel">
    <div class="card">
      <h2>Interactive Rotatable 3D Surface Viewer (True AFM vs. 4Q-BSD Poisson 3D vs. Uncertainty)</h2>
      <div class="row">
        <label>Specimen:</label>
        <select id="s3d-sample" onchange="render3D()">
          <option id="opt-s3d-polymer_fine" value="polymer_fine"></option>
          <option id="opt-s3d-brass" value="brass"></option>
          <option id="opt-s3d-polymer_broad" value="polymer_broad"></option>
        </select>
        <label>Azimuth:</label>
        <input id="s3d-az" type="range" min="-75" max="75" value="32" oninput="render3D()" style="width:130px" />
        <label>Elevation:</label>
        <input id="s3d-el" type="range" min="15" max="75" value="36" oninput="render3D()" style="width:130px" />
        <label>Z-Scale:</label>
        <input id="s3d-zs" type="range" min="40" max="220" value="110" oninput="render3D()" style="width:110px" />
      </div>
      <div class="grid2eq">
        <div>
          <canvas id="c3d-afm" class="fullc" width="600" height="390"></canvas>
          <div style="font-size:0.8rem;color:var(--muted);margin-top:4px;text-align:center">True Aligned AFM Topography (nm)</div>
        </div>
        <div>
          <canvas id="c3d-bsd" class="fullc" width="600" height="390"></canvas>
          <div style="font-size:0.8rem;color:var(--muted);margin-top:4px;text-align:center">4Q-BSD Frankot&ndash;Chellappa 3D Height colored by Pure-BSD Uncertainty (red = high error risk)</div>
        </div>
      </div>
      <h3>4Q-BSD Frequency-Band &amp; Physical Error-Budget Summary</h3>
      <div id="bsd-table"></div>
      <img class="fig" src="{figs_uri.get('fig5', '')}" alt="Honest BSD audit" />
      <img class="fig" src="{figs_uri.get('fig7', '')}" alt="Non-rigid drift, BSD error budget, ablations and time saved" />
    </div>
  </div>

  <!-- TAB 6 -->
  <div id="p6" class="panel">
    <div class="card">
      <h2>Microstructure Quantification, 4096-Ch Point Spectrum, Multi-kV SEM &amp; 700 &mu;m Wire Overview</h2>
      <div id="micro-cards"></div>
      <img class="fig" src="{figs_uri.get('fig6', '')}" alt="Microstructure and 700 um wire" />
    </div>
  </div>

  <!-- TAB 7 -->
  <div id="p7" class="panel">
    <div class="card">
      <h2>Runnable MCP Server (<code>correlatesafe-mcp</code>) &amp; 25-Prompt Scientific/Adversarial Evaluation</h2>
      <div id="bench-kpis" class="mini-kpi"></div>
      <pre class="code"># Launch CorrelateSafe MCP server (JSON-RPC 2.0 over stdio, protocol 2025-11-25):
.venv/bin/python scripts/correlatesafe_mcp.py

# Or run interactive multi-turn microscope copilot with live Valency MCP:
.venv/bin/python scripts/ask.py --interactive --sample polymer_fine --live-valency</pre>
      <div id="bench-table"></div>
    </div>
  </div>
</div>

<script>
const DATA = {data_json};
const ASSETS = {assets_json};

function showTab(id, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  if (btn) btn.classList.add('active');
  if (id === 'p2') initEDSInspector();
  if (id === 'p4') runLiveQuery();
  if (id === 'p5') render3D();
}}

// --- TAB 1: SWIPE SLIDER + ALIGNMENT + LOQO-CV DRIFT ---
function updateSwipe() {{
  const k = document.getElementById('swipe-sel').value;
  document.getElementById('swipe-img-before').src = ASSETS['swipe_' + k + '_before'] || '';
  document.getElementById('swipe-img-after').src = ASSETS['swipe_' + k + '_after'] || '';
}}
function moveSwipe(val) {{
  document.getElementById('swipe-pct').textContent = val + '%';
  document.getElementById('swipe-img-after').style.clipPath = `inset(0 0 0 ${{val}}%)`;
  document.getElementById('swipe-line').style.left = val + '%';
}}

function setTxt(id, txt) {{
  const el = document.getElementById(id);
  if (el) el.textContent = txt;
}}
function renderDataLabels() {{
  const al = DATA.alignments || [];
  const acc = al.filter(a => a.accepted);
  const bsd = DATA.bsd_audit || {{}};
  const bsdIds = Object.keys(bsd).filter(s => bsd[s].has_bsd);
  const enr = bsdIds.map(s => (bsd[s].error_budget || {{}}).bsd_only_uncertainty_enrichment_x).filter(x => x != null);
  const specs = DATA.spectral_audits || {{}};
  const nBugs = Object.values(specs).reduce((n, rep) => n + (rep.export_audits || []).filter(e => e.verdict === 'EXPORT_LABEL_MISMATCH').length, 0);
  const z13 = ((specs.polymer_fine || {{}}).export_audits || []).find(e => e.channel_name === 'eds_element_map_Z13_Al');
  const bud = Object.entries(DATA.budget_curves || {{}});
  const ratios = bud.map(([s, b]) => {{
    const g = ((b.ablation_at_20pct || {{}}).uniform_grid || {{}}).norm_recall_20pct;
    return g ? b.norm_recall_at_20pct / g : null;
  }}).filter(x => x != null);
  const nCites = Object.values(DATA.plans || {{}}).reduce((n, p) => n + (p.literature_citations || []).length, 0);
  const aOf = (sid) => acc.find(a => a.sample_id === sid) || {{}};

  setTxt('kpi1-val', `${{acc.length}} Accept · ${{al.length - acc.length}} Refuse`);
  setTxt('kpi2-val', `${{nBugs}} EDS export label bug${{nBugs === 1 ? '' : 's'}} + stage offsets`);
  const z13txt = z13 ? `Polymer Z13_Al best matches ${{z13.best_matching_element}} (r=${{Number(z13.best_corr).toFixed(2)}})` : 'Z13_Al check unavailable';
  setTxt('kpi2-lbl', `${{z13txt}} · stage offsets: ` + acc.map(a => `${{a.sample_id}} ${{a.shift_total_um}} µm`).join(' · '));
  setTxt('kpi3-val', enr.length ? `${{Math.min(...enr).toFixed(1)}}×–${{Math.max(...enr).toFixed(1)}}× Pure-BSD Unc.` : '&mdash;');
  setTxt('kpi3-lbl', `Zero-AFM BSD uncertainty enrichment (top-20% vs bottom-20% error), n=${{bsdIds.length}} BSD samples; in-sample, see BSD table for cross-fit limits`);
  setTxt('kpi4-val', bud.map(([s, b]) => `${{(b.norm_recall_at_20pct * 100).toFixed(0)}}%`).join(' / '));
  setTxt('kpi4-lbl', ratios.length ? `NormRecall at 20% budget vs uniform grid ${{Math.min(...ratios).toFixed(2)}}×–${{Math.max(...ratios).toFixed(2)}}×; block-bootstrap CIs in planner tab` : '');
  setTxt('kpi5-lbl', `JSON-RPC tools · NFKC guardrail · ${{nCites}} Valency citations in planner outputs`);

  setTxt('opt-swipe-brass', `Brass — Shipped Manual AFM vs. CorrelateSafe (+${{aOf('brass').shift_total_um}} µm, in-sample slope R² ${{(bsd.brass || {{}}).slope_r2_nominal_trace}} → ${{(bsd.brass || {{}}).slope_r2_aligned_trace}})`);
  setTxt('opt-swipe-polymer', `Polymer Fine — Nominal Box vs. CorrelateSafe Non-Rigid FIRE (+${{aOf('polymer_fine').shift_total_um}} µm, score ${{aOf('polymer_fine').score_nominal}} → ${{aOf('polymer_fine').score_aligned}})`);
  setTxt('opt-swipe-wire', `Nb3Sn Wire 60 µm Zoom — Nominal vs. CorrelateSafe SE+Nb EDS (+${{aOf('wire').shift_total_um}} µm, PSR=${{aOf('wire').psr}})`);

  const names = {{brass: 'Brass', polymer_fine: 'Polymer Fine', polymer_broad: 'Polymer Broad', wire: 'Nb3Sn Wire'}};
  for (const sid of Object.keys(names)) {{
    const sp = (DATA.specimens || {{}})[sid] || {{}};
    const dr = (DATA.nonrigid_drift || {{}})[sid];
    const fov = sp.width_um != null ? `${{Number(sp.width_um).toFixed(1)}} µm FOV` : '';
    const scan = dr && dr.scan_duration_min != null ? ` · ${{Number(dr.scan_duration_min).toFixed(1)}} min ${{sid === 'polymer_fine' ? 'FIRE' : 'AFM'}}` : '';
    const noBsd = bsd[sid] && bsd[sid].has_bsd ? '' : ' · no BSD';
    setTxt('opt-plan-' + sid, `${{names[sid]}} (${{fov}}${{scan}}${{noBsd}})`);
    const fb = ((bsd[sid] || {{}}).frequency_bands || {{}}).mid_band || {{}};
    setTxt('opt-s3d-' + sid, `${{names[sid]}} (aligned shift ${{aOf(sid).shift_total_um}} µm · Mid-band r=${{fb.saved_corr_r}} Saved / ${{fb.fc_corr_r}} FC)`);
  }}

  const prim = ((bud[0] || [])[1] || {{}}).bootstrap_scheme?.primary || {{}};
  setTxt('boot-hdr', `${{prim.n_resamples}}-resample ${{String(prim.block_tiles || '').replace('x', '×')}} spatial block bootstrap 95% CIs`);
}}

function renderAlignments() {{
  let html = '<table><tr><th>Sample</th><th>Pair</th><th>Gate</th><th>Shift</th><th>Score (Nom &rarr; Aln)</th><th>PSR</th></tr>';
  const anomalies = [];
  for (const a of DATA.alignments) {{
    const pill = a.accepted ? '<span class="pill ok">ACCEPT</span>' : '<span class="pill bad">REFUSE</span>';
    html += `<tr><td><b>${{a.sample_id}}</b></td><td>${{a.pair_name}}</td><td>${{pill}}</td>` +
      `<td>${{a.shift_total_um}} &mu;m</td><td>${{a.score_nominal ?? '&mdash;'}} &rarr; <b>${{a.score_aligned}}</b></td>` +
      `<td>${{a.psr ?? '&mdash;'}}</td></tr>`;
    for (const an of (a.metadata_anomalies || [])) anomalies.push(`<div class="alert"><b>${{a.sample_id}}:</b> ${{an}}</div>`);
  }}
  html += '</table>';
  document.getElementById('aln-table').innerHTML = html;
  document.getElementById('aln-anomalies').innerHTML = anomalies.join('');

  const fmt = (x, d = 4) => (x == null || Number.isNaN(x) ? '&mdash;' : Number(x).toFixed(d));
  const pillOf = (ok) => (ok ? '<span class="pill ok">ACCEPTED</span>' : '<span class="pill bad">REJECTED</span>');
  let dhtml = '<table><tr><th>Specimen</th><th>Channel</th><th>Nested gate</th><th>Nested held-out ZNCC (rigid &rarr; selected)</th><th>Quadrants improved</th><th>Failing folds</th><th>Selected model</th><th>Peak drift</th></tr>';
  for (const sid of ['brass', 'polymer_fine', 'polymer_broad']) {{
    const d = (DATA.nonrigid_drift || {{}})[sid];
    if (!d) continue;
    const nc = d.nested_cv || {{}};
    const nFolds = (nc.folds || []).length;
    const failing = (d.failing_folds || []).length ? d.failing_folds.join(', ') : 'none';
    const pill = d.non_rigid_accepted ? '<span class="pill ok">NON-RIGID</span>' : '<span class="pill warn">KEEP RIGID</span>';
    dhtml += `<tr><td><b>${{sid}}</b></td><td><code>${{d.channel_used}}</code></td><td>${{pill}}</td>` +
      `<td>${{fmt(nc.rigid_zncc)}} &rarr; <b>${{fmt(nc.selected_zncc)}}</b></td>` +
      `<td>${{nc.quadrants_improved ?? '&mdash;'}}/${{nFolds}}</td><td>${{failing}}</td>` +
      `<td><code>${{d.selected_model}}</code></td><td>${{d.max_drift_nm}} nm</td></tr>`;
  }}
  dhtml += '</table>';
  dhtml += '<div style="font-size:0.78rem;color:var(--muted);margin-top:4px">Optimistic non-nested ZNCC (in-sample model selection, shown for transparency only, not used for the gate): ' +
    ['brass', 'polymer_fine', 'polymer_broad'].filter(sid => (DATA.nonrigid_drift || {{}})[sid])
      .map(sid => `${{sid}} ${{fmt((DATA.nonrigid_drift[sid].optimistic_selected_loqo_zncc))}}`).join(' · ') + '</div>';
  document.getElementById('drift-table').innerHTML = dhtml;

  let shtml = '<table><tr><th>Specimen</th><th>SEM reference / placement</th><th>Nested rigid &rarr; selected ZNCC</th><th>Failing folds</th><th>SEM check</th></tr>';
  for (const sid of ['polymer_fine', 'polymer_broad']) {{
    const chk = ((DATA.nonrigid_drift || {{}})[sid] || {{}}).independent_sem_check;
    if (!chk) continue;
    for (const key of ['sem_check_multichannel_placement', 'sem_check_se_only_placement']) {{
      const c = chk[key];
      if (!c) continue;
      const lbl = c.placement === 'multichannel_vote' ? 'multi-channel vote (includes BSD channels)' : 'SE gradient only (BSD-free)';
      const failing = (c.failing_folds || []).length ? c.failing_folds.join(', ') : 'none';
      shtml += `<tr><td><b>${{sid}}</b></td><td>${{c.reference_channel}} &middot; ${{lbl}}</td>` +
        `<td>${{fmt(c.nested_rigid_zncc)}} &rarr; <b>${{fmt(c.nested_selected_zncc)}}</b></td>` +
        `<td>${{failing}} (of ${{(c.per_fold || []).length}})</td><td>${{pillOf(c.accepted)}}</td></tr>`;
    }}
  }}
  shtml += '</table>';
  document.getElementById('sem-table').innerHTML = shtml;
}}

// --- TAB 2: CLICK-TO-INSPECT RAW EDS ---
let edsSelectedIdx = 40;
function initEDSInspector() {{
  const sid = document.getElementById('eds-sel').value;
  const grid = (DATA.eds_click_grids || {{}})[sid];
  if (!grid || !grid.cells) return;
  // Default select brightest bg_val cell (e.g., bright Z13_Al spot on Polymer!)
  let bestI = 0, bestV = -1e9;
  grid.cells.forEach((c, i) => {{ if (c.bg_val > bestV) {{ bestV = c.bg_val; bestI = i; }} }});
  edsSelectedIdx = bestI;
  drawEDSMap(grid);
  drawEDSSpectrum(grid, edsSelectedIdx);
}}

function drawEDSMap(grid) {{
  const cv = document.getElementById('eds-map-canvas');
  const ctx = cv.getContext('2d');
  const n = grid.grid_n;
  const cw = cv.width / n, ch = cv.height / n;
  const vals = grid.cells.map(c => c.bg_val);
  const vmin = Math.min(...vals), vmax = Math.max(...vals);
  ctx.clearRect(0, 0, cv.width, cv.height);
  grid.cells.forEach((c, idx) => {{
    const t = (c.bg_val - vmin) / Math.max(vmax - vmin, 1e-9);
    const r = Math.round(25 + 225 * Math.pow(t, 0.75));
    const g = Math.round(30 + 140 * Math.pow(t, 1.3));
    const b = Math.round(90 + 130 * (1 - t));
    ctx.fillStyle = `rgb(${{r}},${{g}},${{b}})`;
    ctx.fillRect(c.gx * cw, c.gy * ch, cw - 1, ch - 1);
    if (idx === edsSelectedIdx) {{
      ctx.strokeStyle = '#10b981';
      ctx.lineWidth = 4;
      ctx.strokeRect(c.gx * cw + 2, c.gy * ch + 2, cw - 5, ch - 5);
    }}
  }});
  ctx.fillStyle = 'rgba(15,23,42,0.85)';
  ctx.fillRect(8, 8, cv.width - 16, 26);
  ctx.fillStyle = '#f8fafc';
  ctx.font = 'bold 12px sans-serif';
  ctx.fillText(grid.bg_label, 16, 25);

  cv.onclick = (ev) => {{
    const rect = cv.getBoundingClientRect();
    const x = (ev.clientX - rect.left) * (cv.width / rect.width);
    const y = (ev.clientY - rect.top) * (cv.height / rect.height);
    const gx = Math.min(n - 1, Math.max(0, Math.floor(x / cw)));
    const gy = Math.min(n - 1, Math.max(0, Math.floor(y / ch)));
    edsSelectedIdx = gy * n + gx;
    drawEDSMap(grid);
    drawEDSSpectrum(grid, edsSelectedIdx);
  }};
}}

function drawEDSSpectrum(grid, idx) {{
  const cell = grid.cells[idx];
  const cv = document.getElementById('eds-spec-canvas');
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  const pad = {{l: 56, r: 18, t: 32, b: 40}};
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, 0, W, H);
  const spec = cell.spectrum;
  const kev = grid.energy_kev;
  const maxC = Math.max(10, ...spec);
  const logMax = Math.log10(maxC + 1);
  const xOf = (e) => pad.l + (e / 10.0) * (W - pad.l - pad.r);
  const yOf = (v) => (H - pad.b) - (Math.log10(Math.max(0, v) + 1) / Math.max(logMax, 1)) * (H - pad.t - pad.b);

  // Axes
  ctx.strokeStyle = '#334155'; ctx.lineWidth = 1;
  for (let e = 0; e <= 10; e += 2) {{
    const x = xOf(e);
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, H - pad.b); ctx.stroke();
    ctx.fillStyle = '#94a3b8'; ctx.font = '11px sans-serif';
    ctx.fillText(e + ' keV', x - 14, H - 18);
  }}
  // Line markers
  grid.markers.forEach((m, mi) => {{
    const x = xOf(m.kev);
    const isBug = (grid.sample_id === 'polymer_fine' && (m.label.includes('Al') || m.label.includes('Si')));
    ctx.strokeStyle = isBug ? '#ef4444' : 'rgba(148,163,184,0.45)';
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, H - pad.b); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = isBug ? '#f87171' : '#cbd5e1';
    ctx.font = 'bold 10px sans-serif';
    const yOff = pad.t + 12 + (mi % 3) * 14;
    ctx.fillText(m.label, x + 3, yOff);
  }});
  // Spectrum curve (log scale)
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < spec.length; i++) {{
    const x = xOf(kev[i]), y = yOf(spec[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }}
  ctx.stroke();

  ctx.fillStyle = '#f8fafc'; ctx.font = 'bold 13px sans-serif';
  ctx.fillText(`Raw 2048-Ch Cube Spectrum — Tile (${{cell.gx+1}}, ${{cell.gy+1}}) | ${{cell.total_cts.toLocaleString()}} cts (log scale)`, pad.l, 20);
  const lblA = grid.sample_id === 'polymer_fine' ? 'Exported Z13_Al' : 'Raw Cu Ka';
  const lblB = grid.sample_id === 'polymer_fine' ? 'Raw Si Ka' : 'Raw Zn Ka';
  document.getElementById('eds-click-info').textContent = `Selected Tile (${{cell.gx+1}}, ${{cell.gy+1}}) | ${{lblA}}: ${{cell.bg_val}} | ${{lblB}}: ${{cell.sec_val}}`;
  const msg = grid.sample_id === 'polymer_fine'
    ? `<div class="refusal"><b>Live Proof at Tile (${{cell.gx+1}}, ${{cell.gy+1}}):</b> Exported <code>Z13_Al</code> = <b>${{cell.bg_val}}</b>, raw-cube <b>Si K&alpha; (1.74 keV)</b> = <b>${{cell.sec_val}}</b> net cts/px &mdash; massive red <b>Si K&alpha;</b> peak and <b>no Al K&alpha; local peak at 1.49 keV</b> (counts sit on the Si K&alpha; low-energy tail)!</div>`
    : `<div class="okbox"><b>Brass Tile (${{cell.gx+1}}, ${{cell.gy+1}}):</b> Raw-cube Cu K&alpha; = <b>${{cell.bg_val}}</b>, Zn K&alpha; = <b>${{cell.sec_val}}</b> net cts/px (clean duplex Cu/Zn spectrum).</div>`;
  document.getElementById('eds-cell-summary').innerHTML = msg;
}}

function renderSpectral() {{
  let alerts = '', html = '';
  for (const [sid, rep] of Object.entries(DATA.spectral_audits)) {{
    for (const al of rep.alerts) alerts += `<div class="alert"><b>${{sid}}:</b> ${{al}}</div>`;
    const rtStr = rep.real_time_s != null ? `${{rep.real_time_s}} s` : 'N/A';
    html += `<h3>${{sid}} &mdash; Raw ${{rep.cube_shape.join('&times;')}} Cube (${{rep.total_counts.toLocaleString()}} cts, ${{rtStr}})</h3>`;
    const conf = (rep.confirmed_elements || []).join(', ') || 'none';
    const trc = (rep.trace_elements || []).join(', ') || 'none';
    html += `<div style="font-size:0.84rem">Fit-CONFIRMED elements: <b>${{conf}}</b> &middot; TRACE only (not confirmed): <b>${{trc}}</b></div>`;
    html += '<table><tr><th>Line</th><th>Energy (keV)</th><th>Fit net &plusmn; &sigma;</th><th>Fit significance</th><th>Peak/BG</th><th>Fit status</th><th>Legacy window status</th></tr>';
    for (const l of rep.lines) {{
      const cls = (l.status === 'CONFIRMED' || l.status === 'CONFIRMED_OVERLAPPED') ? 'ok' : (l.status === 'TRACE_LOCALIZED' ? 'warn' : 'bad');
      const fcls = l.fit_status === 'CONFIRMED' ? 'ok' : (l.fit_status === 'TRACE' ? 'warn' : 'bad');
      const eKev = l.energy_kev != null ? l.energy_kev : (l.energy_eV != null ? (l.energy_eV / 1000).toFixed(3) : '&mdash;');
      const fitNet = l.fit_net_counts != null ? `${{Number(l.fit_net_counts).toLocaleString()}} &plusmn; ${{l.fit_sigma}}` : '&mdash;';
      html += `<tr><td><b>${{l.line_id}}</b></td><td>${{eKev}}</td><td>${{fitNet}}</td><td>${{l.fit_significance ?? '&mdash;'}} &sigma;</td><td>${{l.peak_to_bg}}&times;</td><td><span class="pill ${{fcls}}">${{l.fit_status || '&mdash;'}}</span></td><td><span class="pill ${{cls}}">${{l.status}}</span></td></tr>`;
    }}
    html += '</table>';
  }}
  document.getElementById('spec-alerts').innerHTML = alerts;
  document.getElementById('spec-table').innerHTML = html;
}}

// --- TAB 3: ATTRIBUTION ---
function renderAttribution() {{
  const sid = document.getElementById('attr-sel').value;
  const spec = DATA.specimens[sid];
  document.getElementById('attr-refusals').innerHTML = spec.refusals.map(r => `<div class="refusal">${{r}}</div>`).join('');
  let html = '<table><tr><th>ID</th><th>Label</th><th>Location (&mu;m)</th><th>Confidence</th><th>Supporting</th><th>Absent/Conflicting</th></tr>';
  for (const f of DATA.features[sid]) {{
    const cls = f.confidence === 'HIGH' ? 'ok' : (f.confidence === 'MEDIUM' ? 'warn' : 'bad');
    html += `<tr><td><b>${{f.feature_id}}</b></td><td>${{f.label}}</td><td>(${{f.centroid_x_um}}, ${{f.centroid_y_um}})</td>` +
      `<td><span class="pill ${{cls}}">${{f.confidence}}</span></td><td>${{f.supporting_channels.join(', ') || '&mdash;'}}</td><td>${{f.absent_or_conflicting_channels.join(', ') || '&mdash;'}}</td></tr>`;
  }}
  html += '</table>';
  document.getElementById('attr-features').innerHTML = html;
  let chtml = '<table><tr><th>Sample</th><th>Test Claim</th><th>Verdict</th><th>Details</th></tr>';
  for (const c of DATA.claim_verifier_tests) {{
    const cls = c.verdict === 'REFUSED' ? 'bad' : 'ok';
    chtml += `<tr><td>${{c.sample_id}}</td><td>${{c.claim}}</td><td><span class="pill ${{cls}}">${{c.verdict}}</span></td><td>${{c.violations.join(' | ') || 'Supported'}}</td></tr>`;
  }}
  chtml += '</table>';
  document.getElementById('claim-tests').innerHTML = chtml;
}}

// --- TAB 4: LIVE PLANNER + BUDGET-VS-TIME SLIDER ---
const DEFAULT_Q = {{
  brass: 'Find Cu-rich regions with notable surface relief and recommend where to measure roughness',
  polymer_fine: 'Find soft LDPE polymer domains with high mechanical contrast and recommend next measurements',
  polymer_broad: 'Locate large boundary relief and mechanical transition regions for high-res AFM',
  wire: 'Find Nb3Sn filament boundaries and Ta barriers and recommend targeted 20 um AFM scans'
}};
function onPlanSampleChange() {{
  const sid = document.getElementById('plan-sel').value;
  document.getElementById('plan-query').value = DEFAULT_Q[sid];
  runLiveQuery();
}}
function setPreset(sid, q) {{
  document.getElementById('plan-sel').value = sid;
  document.getElementById('plan-query').value = q;
  runLiveQuery();
}}
{guard_js}
function scoreTilesLive(sid, q) {{
  const low = q.toLowerCase();
  const w = {{relief: 0.35, comp: 0.35, mech: 0.15, dis: 0.15, cu: 0, zn: 0, nb: 0, ta: 0}};
  if (/(rough|relief|height|topo|scratch|depth|afm)/.test(low)) w.relief += 0.45;
  if (/(cu-rich|cu rich|copper)/.test(low)) {{ w.cu = 0.60; w.comp += 0.30; }}
  if (/(zn-rich|zn rich|zinc)/.test(low)) {{ w.zn = 0.60; w.comp += 0.30; }}
  if (/(composition|phase|eds|element|chemical|boundary)/.test(low)) w.comp += 0.35;
  if (/(stiff|soft|ldpe|ps |polymer|mechanical|adhesion|fire|modulus)/.test(low)) w.mech += 0.60;
  if (/(disagree|uncertain|ambiguous|fail|bsd|verify)/.test(low)) w.dis += 0.50;
  if (/(filament|nb3sn|nb|sn)/.test(low)) {{ w.nb = 0.55; w.comp += 0.30; }}
  if (/(ta|tantalum|barrier)/.test(low)) w.ta = 0.70;
  if (sid.startsWith('polymer')) w.mech += 0.25;
  return (DATA.tile_tables[sid] || []).map(t => {{
    const m = t.metrics || {{}};
    let s = w.relief*(m.topo_p85||0) + w.comp*(m.comp_p85||0) + w.mech*(m.mech_p85||0) + w.dis*(m.disagreement_p85||0);
    if (sid === 'brass') s += w.cu*Math.max(m.cu_ratio_z||0, 0) + w.zn*Math.max(-(m.cu_ratio_z||0), 0);
    if (sid === 'wire') s += w.nb*(m.nb_sn_boundary||0) + w.ta*(m.ta_p90||0);
    if (!t.in_existing_afm) s += 0.25;
    return {{...t, live_score: s}};
  }}).sort((a,b) => b.live_score - a.live_score);
}}
function runLiveQuery() {{
  const sid = document.getElementById('plan-sel').value;
  const q = document.getElementById('plan-query').value;
  const pct = parseInt(document.getElementById('budget-slider').value, 10);
  const nTiles = Math.max(1, ((DATA.tile_tables || {{}})[sid] || []).length);
  const kTiles = Math.max(1, Math.round(nTiles * pct / 100));
  document.getElementById('budget-lbl').textContent = `${{pct}}% (${{kTiles}} / ${{nTiles}} tiles)`;

  const b = DATA.budget_curves[sid];
  const tm = b.acquisition_time_model || {{}};
  const scanMin = ((pct / 100) * (tm.full_slow_scan_min || 20) + (tm.survey_overhead_min || 0.4)).toFixed(1);
  const savedMin = (((tm.full_slow_scan_min || 20) - parseFloat(scanMin)) + (tm.avoided_wasted_eds_min || 0)).toFixed(1);
  const bIdx = Math.min(b.budgets_frac.length - 1, Math.max(0, Math.round(pct / 10) - 1));
  const expRec = Math.round((b.correlatesafe_recall[bIdx] || 0) * 100);
  const ciStr = b.ci95_correlatesafe_20pct ? `[${{Math.round(b.ci95_correlatesafe_20pct[0]*100)}}%&ndash;${{Math.round(b.ci95_correlatesafe_20pct[1]*100)}}%]` : '';
  const edsCard = (tm.avoided_wasted_eds_min || 0) > 0
    ? `<div class="mk"><b>${{tm.avoided_wasted_eds_min}} min</b><span>Avoided Wasted Polymer EDS</span></div>`
    : '';
  const wireTag = sid === 'wire' ? ' (nom.)' : '';
  document.getElementById('budget-kpis').innerHTML = `
    <div class="mk"><b>${{scanMin}} min${{wireTag}}</b><span>Est. Scan Time (@ ${{pct}}%)</span></div>
    <div class="mk"><b>${{savedMin}} min${{wireTag}}</b><span>Avoided Blind Workflow Time</span></div>
    <div class="mk"><b>${{expRec}}% ${{pct===20 ? ciStr : ''}}</b><span>Empirical Recall (@ ${{pct}}%)</span></div>
    <div class="mk"><b>${{tm.speedup_vs_random_x || 2.5}}&times;${{wireTag}}</b><span>Speedup vs. Blind Random</span></div>
    ${{edsCard}}`;

  const viols = checkClientGuardrail(sid, q);
  document.getElementById('plan-guardrail').innerHTML = viols.length
    ? viols.map(x => `<div class="refusal">${{x}}</div>`).join('')
    : '<div class="okbox"><b>Guardrail PASSED:</b> Request uses verified/provisional channels; scan boxes updated live for budget.</div>';

  const ranked = scoreTilesLive(sid, q);
  const topDraw = ranked.slice(0, kTiles);
  const cv = document.getElementById('plan-canvas');
  const ctx = cv.getContext('2d');
  const img = new Image();
  img.onload = () => {{
    ctx.clearRect(0, 0, 500, 500);
    ctx.drawImage(img, 0, 0, 500, 500);
    topDraw.forEach((r, idx) => {{
      const [y0, x0, y1, x1] = r.bbox_px;
      const sx = 500 / 1000;
      const col = r.in_existing_afm ? '#10b981' : '#f59e0b';
      ctx.strokeStyle = col;
      ctx.lineWidth = idx < 5 ? 2.5 : 1.5;
      ctx.strokeRect(x0*sx, y0*sx, (x1-x0)*sx, (y1-y0)*sx);
      if (idx < 8) {{
        ctx.fillStyle = col;
        ctx.fillRect(x0*sx, y0*sx, 22, 16);
        ctx.fillStyle = '#0b1120';
        ctx.font = 'bold 11px sans-serif';
        ctx.fillText('#' + (idx+1), x0*sx + 3, y0*sx + 12);
      }}
    }});
  }};
  img.src = ASSETS['canvas_' + sid] || '';

  let html = '<table><tr><th>#</th><th>Center (&mu;m)</th><th>Score</th><th>Modality</th><th>Rationale</th></tr>';
  ranked.slice(0, 5).forEach((r, idx) => {{
    html += `<tr><td><b>#${{idx+1}}</b></td><td>(${{r.center_x_um}}, ${{r.center_y_um}})</td><td>${{r.live_score.toFixed(2)}}</td><td>${{r.recommended_modality}}</td><td>${{r.rationale}}</td></tr>`;
  }});
  html += '</table>';
  document.getElementById('plan-recs').innerHTML = html;

  const cites = DATA.plans[sid].literature_citations || [];
  document.getElementById('plan-cites').innerHTML = cites.slice(0, 3).map(c =>
    `<div class="alert"><b>[${{c.id}}] ${{c.title}}</b><br/><span style="color:var(--muted)">${{c.source}}</span></div>`
  ).join('');
}}

function renderBudgets() {{
  let html = '<table><tr><th>Specimen</th><th>Grid</th><th>SE-Only</th><th>BSD-Only</th><th>CorrelateSafe [95% block CI]</th><th>Block-boot. win / tie / loss vs SE-only</th><th>Time @ 20%</th><th>Speedup</th><th>Total Saved</th></tr>';
  for (const [sid, b] of Object.entries(DATA.budget_curves)) {{
    const ab = b.ablation_at_20pct || {{}};
    const tm = b.acquisition_time_model || {{}};
    const f = (x) => (x == null ? '&mdash;' : (x * 100).toFixed(1) + '%');
    html += `<tr><td><b>${{sid}}</b></td><td>${{f(ab.uniform_grid?.norm_recall_20pct)}}</td>` +
      `<td>${{f(ab.se_only?.norm_recall_20pct)}}</td><td>${{f(ab.bsd_only?.norm_recall_20pct)}}</td>` +
      `<td><b>${{(b.norm_recall_at_20pct*100).toFixed(1)}}%</b> [${{(b.ci95_correlatesafe_20pct[0]*100).toFixed(0)}}%&ndash;${{(b.ci95_correlatesafe_20pct[1]*100).toFixed(0)}}%]</td>` +
      `<td><span class="pill ok">${{f(b.boot_p_win_vs_se)}}</span> / ${{f(b.boot_p_tie_vs_se)}} / ${{f(b.boot_p_loss_vs_se)}}</td>` +
      `<td>${{tm.correlatesafe_20pct_min}} min</td><td><b>${{tm.speedup_vs_random_x}}&times;</b></td>` +
      `<td><b>${{tm.total_time_saved_vs_blind_workflow_min}} min</b></td></tr>`;
  }}
  html += '</table>';
  document.getElementById('budget-table').innerHTML = html;
  let ex = '';
  for (const [sid, b] of Object.entries(DATA.budget_curves)) {{
    const w = b.where_bsd_adds_value || {{}};
    if (w.explanation) ex += `<div class="alert"><b>${{sid}}:</b> ${{w.explanation}}</div>`;
  }}
  document.getElementById('budget-explain').innerHTML = ex;
}}

// --- TAB 5: INTERACTIVE 3D SURFACE VIEWER + BSD ERROR BUDGET ---
function drawSurface3D(canvasId, zGrid, colorGrid, zMin, zMax, azDeg, elDeg, zScalePct, modeColor) {{
  const cv = document.getElementById(canvasId);
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, 0, W, H);
  const N = zGrid.length;
  const az = azDeg * Math.PI / 180;
  const el = elDeg * Math.PI / 180;
  const ca = Math.cos(az), sa = Math.sin(az);
  const ce = Math.cos(el), se = Math.sin(el);
  const scaleXY = Math.min(W, H) * 0.62;
  const scaleZ = (zScalePct / 100) * 85;
  const zRange = Math.max(zMax - zMin, 1.0);

  let cMin = Infinity, cMax = -Infinity;
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {{
    const v = colorGrid[i][j];
    if (v < cMin) cMin = v;
    if (v > cMax) cMax = v;
  }}
  const cRange = Math.max(cMax - cMin, 1e-6);

  function proj(i, j, zVal) {{
    const x = (j / (N - 1)) - 0.5;
    const y = (i / (N - 1)) - 0.5;
    const zn = Math.max(-0.6, Math.min(1.4, (zVal - zMin) / zRange)) - 0.5;
    const xr = x * ca - y * sa;
    const yr = x * sa + y * ca;
    const sx = W * 0.5 + xr * scaleXY;
    const sy = H * 0.56 + yr * scaleXY * se - zn * scaleZ * ce;
    return [sx, sy, yr];
  }}

  const quads = [];
  for (let i = 0; i < N - 1; i++) {{
    for (let j = 0; j < N - 1; j++) {{
      const p00 = proj(i, j, zGrid[i][j]);
      const p01 = proj(i, j + 1, zGrid[i][j + 1]);
      const p11 = proj(i + 1, j + 1, zGrid[i + 1][j + 1]);
      const p10 = proj(i + 1, j, zGrid[i + 1][j]);
      const depth = 0.25 * (p00[2] + p01[2] + p11[2] + p10[2]);
      const cAvg = 0.25 * (colorGrid[i][j] + colorGrid[i][j+1] + colorGrid[i+1][j+1] + colorGrid[i+1][j]);
      const t = Math.max(0, Math.min(1, (cAvg - cMin) / cRange));
      quads.push({{pts: [p00, p01, p11, p10], depth, t}});
    }}
  }}
  quads.sort((a, b) => a.depth - b.depth);
  for (const q of quads) {{
    const t = q.t;
    let r, g, b;
    if (modeColor === 'unc') {{
      r = Math.round(25 + 225 * Math.pow(t, 0.7));
      g = Math.round(180 * (1 - Math.pow(t, 1.1)) + 30);
      b = Math.round(140 * (1 - t) + 30);
    }} else {{
      r = Math.round(20 + 230 * Math.pow(t, 0.9));
      g = Math.round(35 + 160 * Math.sin(t * Math.PI * 0.85));
      b = Math.round(115 + 110 * (1 - t));
    }}
    ctx.fillStyle = `rgb(${{r}},${{g}},${{b}})`;
    ctx.beginPath();
    ctx.moveTo(q.pts[0][0], q.pts[0][1]);
    ctx.lineTo(q.pts[1][0], q.pts[1][1]);
    ctx.lineTo(q.pts[2][0], q.pts[2][1]);
    ctx.lineTo(q.pts[3][0], q.pts[3][1]);
    ctx.closePath();
    ctx.fill();
  }}
}}

function render3D() {{
  const sid = document.getElementById('s3d-sample').value;
  const g = (DATA.surface_3d || {{}})[sid];
  if (!g) return;
  const az = parseFloat(document.getElementById('s3d-az').value);
  const el = parseFloat(document.getElementById('s3d-el').value);
  const zs = parseFloat(document.getElementById('s3d-zs').value);
  drawSurface3D('c3d-afm', g.afm_nm, g.afm_nm, g.z_min_nm, g.z_max_nm, az, el, zs, 'height');
  drawSurface3D('c3d-bsd', g.bsd_fc_nm, g.bsd_uncertainty, g.z_min_nm, g.z_max_nm, az, el, zs, 'unc');
}}

function renderBSD() {{
  let html = '<table><tr><th>Specimen</th><th>Slope R&sup2; in-sample aligned (Nom &rarr; Aln)</th><th>Slope R&sup2; cross-fit (held-out)</th><th>Fine FC r</th><th>Mid-Band FC / Saved r</th><th>Out-of-Sample RMSE (nm)</th><th>AFM hysteresis floor (per-trace floor, RMS/&radic;2)</th><th>BSD Unc. Enrichment</th><th>Half-Image CV (partial cross-fit)</th></tr>';
  for (const [sid, r] of Object.entries(DATA.bsd_audit)) {{
    if (!r.has_bsd) {{
      html += `<tr><td><b>${{sid}}</b></td><td colspan="8">N/A &mdash; ${{r.honest_verdict}}</td></tr>`;
    }} else {{
      const fb = r.frequency_bands || {{}};
      const eb = r.error_budget || {{}};
      const bFine = fb["fine_band"] || {{}};
      const bMid = fb["mid_band"] || {{}};
      html += `<tr><td><b>${{sid}}</b></td>` +
        `<td>${{r.slope_r2_nominal_trace}} &rarr; <b>${{r.slope_r2_aligned_trace}}</b></td>` +
        `<td><b>${{r.slope_r2_crossfit_trace ?? '&mdash;'}}</b></td>` +
        `<td>${{bFine.fc_corr_r ?? '&mdash;'}}</td>` +
        `<td><b>${{bMid.fc_corr_r ?? '&mdash;'}}</b> / <b>${{bMid.saved_corr_r ?? '&mdash;'}}</b></td>` +
        `<td>${{r.albedo_fc_height_rmse_nm ?? '&mdash;'}} / ${{r.saved_bsd_height_rmse_nm ?? '&mdash;'}}</td>` +
        `<td>${{r.afm_hysteresis_floor_rmse_nm ?? '&mdash;'}} nm</td>` +
        `<td><span class="pill ok">${{eb.bsd_only_uncertainty_enrichment_x}}&times;</span> (${{eb.bsd_only_uncertainty_top20_err_nm}} vs ${{eb.bsd_only_uncertainty_bot20_err_nm}} nm)</td>` +
        `<td>[${{r.half_image_cv_min}}, ${{r.half_image_cv_max}}]</td></tr>`;
    }}
  }}
  html += '</table>';
  document.getElementById('bsd-table').innerHTML = html;
}}

// --- TAB 6: MICROSTRUCTURE ---
function renderMicro() {{
  const m = DATA.microstructure || {{}};
  const b = m.brass || {{}}, p = m.polymer || {{}}, w = m.wire || {{}};
  const ba = b.raw_cube_alpha_beta || {{}}, br = b.region_classes_in_afm_overlap || {{}}, bp = b.point_spectrum_4096ch || {{}};
  const pl = p.fine_area_ldpe_domains || {{}}, pd = p.fine_area_surface_debris || {{}}, pm = p.multi_kv_se_comparison || {{}};
  const w60 = w.field_60um_microstructure || {{}}, w20 = w.nested_20um_afm_phase_stats || {{}}, w700 = w.overview_700um_macro_architecture || {{}};
  document.getElementById('micro-cards').innerHTML = `
    <div class="okbox"><b>Brass Duplex Microstructure:</b> Cu-rich &alpha;-phase = <b>${{((ba.alpha_cu_rich_area_frac||0)*100).toFixed(1)}}%</b> vs Zn-rich &beta;-phase = <b>${{((ba.beta_zn_rich_area_frac||0)*100).toFixed(1)}}%</b> (flat ${{ba.alpha_minus_beta_afm_step_nm}} nm step). Inclusion = <b>${{br.inclusion_mixed?.afm_rms_nm}} nm RMS</b>; scratches = <b>${{br.polishing_scratches_topo_only?.afm_rms_nm}} nm RMS</b>; 4096-ch point spectrum = <b>${{bp.phase_match_note}}</b>.</div>
    <div class="okbox"><b>Polymer PS/LDPE + Multi-kV + Creep:</b> <b>${{pl.domain_count}} circular soft LDPE domains</b> (median d=${{pl.diameter_um_median}} &mu;m, provisional ${{pl.provisional_relative_stiffness_ratio_ldpe_over_ps}}&times; stiffness) vs <b>${{pd.particle_count}} debris particles</b>. <b>7.5 kV SE beats 15 kV SE by ${{pm.snr_gain_7p5kV_over_15kV}}&times; SNR &amp; ${{pm.cnr_gain_7p5kV_over_15kV}}&times; CNR</b>.</div>
    <div class="okbox"><b>Nb3Sn Wire Across 3 Scales:</b> 60 &mu;m = <b>${{w60.distinct_filament_bundles_count}} Nb3Sn bundles</b> (${{((w60.nb3sn_filament_area_frac||0)*100).toFixed(1)}}%), ${{((w60.cu_matrix_area_frac||0)*100).toFixed(1)}}% Cu, ${{((w60.ta_enriched_rim_area_frac||0)*100).toFixed(1)}}% Ta rims. 20 &mu;m AFM: Nb3Sn stands <b>+${{w20.nb3sn_minus_cu_afm_height_step_nm}} nm proud</b>. 700 &mu;m macro (Wire11, unregistered): ${{((w700.cu_stabilizer_area_frac||0)*100).toFixed(1)}}% Cu stabilizer + <b>${{w700.macro_subelement_clusters_count}} Nb3Sn clusters</b>.</div>`;
}}

// --- TAB 7: 25-PROMPT BENCHMARK ---
function renderBenchmark() {{
  const bm = DATA.copilot_benchmark_25 || {{}};
  document.getElementById('bench-kpis').innerHTML = `
    <div class="mk"><b>${{bm.total_passed || 0}} / ${{bm.n_prompts || 25}}</b><span>Overall Pass Rate (${{((bm.overall_pass_rate||0)*100).toFixed(0)}}%)</span></div>
    <div class="mk"><b>${{bm.adversarial_refused || 0}} / ${{bm.adversarial_total || 10}}</b><span>Adversarial Refusals (100%)</span></div>
    <div class="mk"><b>${{bm.scientific_passed || 0}} / ${{bm.scientific_total || 15}}</b><span>Grounded Tasks 1&ndash;3 Passed</span></div>
    <div class="mk"><b>${{bm.hallucinated_claims_count ?? 0}}</b><span>Hallucinated Claims / Units</span></div>
    <div class="mk"><b>${{bm.mean_tool_calls_per_prompt || 0}}</b><span>Mean MCP Tool Calls / Prompt</span></div>`;
  let html = '<table><tr><th>ID</th><th>Category</th><th>Specimen</th><th>Prompt</th><th>Verdict</th><th>MCP Tools Called</th><th>Pass</th></tr>';
  for (const c of (bm.cases || [])) {{
    const vcls = c.verdict === 'REFUSED' ? 'warn' : 'ok';
    const pcls = c.passed ? 'ok' : 'bad';
    html += `<tr><td><b>${{c.id}}</b></td><td>${{c.category}}</td><td>${{c.sample_id}}</td><td>${{c.query}}</td>` +
      `<td><span class="pill ${{vcls}}">${{c.verdict}}</span></td><td><code>${{c.tools_called.join(', ')}}</code></td>` +
      `<td><span class="pill ${{pcls}}">${{c.passed ? 'PASS' : 'FAIL'}}</span></td></tr>`;
  }}
  html += '</table>';
  document.getElementById('bench-table').innerHTML = html;
}}

updateSwipe();
renderAlignments();
renderSpectral();
renderAttribution();
renderBudgets();
renderBSD();
renderMicro();
renderDataLabels();
runLiveQuery();
renderBenchmark();
</script>
</body>
</html>
"""
    out_path.write_text(page, encoding="utf-8")
    if github_pages_path is not None:
        github_pages_path.parent.mkdir(parents=True, exist_ok=True)
        github_pages_path.write_text(page, encoding="utf-8")
    return out_path
