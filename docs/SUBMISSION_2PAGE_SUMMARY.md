# CorrelateSafe: Physics-Verified Correlative Microscopy Copilot & Active Measurement Planner

**Microscopy Hackathon 3 — Challenge 1.22 (Quantum Design USA: *Find It, Measure It*)**
**Author:** Maadhav V H (`vhmaadhav.com`) · **Code & Live Explorer:** `https://github.com/vhmaadhav/correlatesafe`

---

## 1. Scientific Problem & Core Findings
Correlative **SEM + 4Q-BSD + AFM/FIRE + EDS** on Quantum Design's FusionScope enables fast SEM/BSD surveys to guide slower AFM and EDS scans. Auditing all three Challenge 1.22 datasets (**Duplex Brass**, **PS/LDPE Polymer Fine & Broad**, and **Nb₃Sn Superconducting Wire at 20 / 60 / 700 µm**) uncovered **2 data/export bugs**, **2 large stage/manual alignment offsets**, and **nonlinear slow-scan AFM piezo creep** that silently corrupt naive multimodal AI:

1. **Brass Manual AFM→SEM Shift (`2.18 µm`):** Shipped visual alignment is offset `(dy=-25, dx=+74 px)`. Automated alignment recovers the shift (full-overlap slope $R^2$: `0.016 → 0.396` trace, `0.025 → 0.378` retrace; note full-overlap $R^2$ is an optimistic upper bound since alignment optimizes slope $R^2$, while spatially-blocked half-image CV spans `[-0.11, +0.33]`).
2. **Polymer Slow-Scan Piezo Creep (`33.3 min` FIRE @ `0.25 Hz`) & Stage Offsets (`4.72 / 5.29 µm`):** Beyond rigid offsets (`PSR = 26.2` Fine, `7.9` Broad), our **Leave-One-Quadrant-Out CV (LOQO-CV)** slow-scan drift model cuts out-of-sample error from **`221.4 → 76.7 nm`** on Polymer Fine (`affine_y_quad`, BSD ZNCC `0.634 → 0.857`, peak modeled drift `737 nm`) and **`252.4 → 116.2 nm`** on Polymer Broad (`slow_scan_y_quad`, BSD ZNCC `0.524 → 0.643`, peak `375 nm`). **SEM-SE-referenced check** (initial placement from multi-channel alignment; model selection shares the 4 LOQO folds, with nested selection ~0.02 lower and still passing): fitting LOQO-CV drift strictly against **SEM SE gradients** improves Polymer Fine (`0.524 → 0.657`, `3/4` quadrants) and Polymer Broad (`0.176 → 0.323`, `slow_scan_y`, `4/4` quadrants). Stiff metallic Brass (`0.5 Hz`, `16.7 min`) rightly **keeps Rigid**.
3. **Polymer Raw EDS Export Mismatch & `67.5-Min` Wasted Scan:** Auditing the raw `90×90×2048` cube (`80.8M` cts, `4,050 s`) with neighbor-safe continuum subtraction proves `element_map_Z13_Al.tif` correlates **`r = 0.921`** with raw **Si Kα (`1.74 keV`)** (consistent with an off-by-one atomic-number index), `Z14_Si` is noise (`r = -0.011`), `Al Kα` has no local maximum (counts sit on the Si Kα tail), and `11/12` exported maps are phantom noise (`mean C Kα = 0.1` cts/px).
4. **Nb₃Sn Wire Shift (`1.64 µm`) & `AFM60` Scale Bug:** `60 µm` EDS shifts `(+0.66, +1.50) µm` (`PSR = 14.1`), and `afm_topography_retrace_60um_500px.tif` (labeled `60 µm`) matches the `20 µm` AFM scan **1:1 (`ZNCC = 0.974`)** and localizes inside `SE60` at `20 µm` (`PSR = 13.1`). Both negative controls (`Brass Survey ~290 µm away` and `Wire11 700 µm ↔ Wire10 60 µm`) are strictly **REFUSED**.

---

## 2. Physics-Verified Architecture (Tasks 1, 2 & 3)

- **Pillar 1 — Alignment, LOQO-CV Non-Rigid Drift & Match/Reject Gate (`fig1`, `fig7`):** Multi-channel FFT ZNCC + PSR + 2×2 quadrant stability (`5/5` accept, `2/2` refuse) + LOQO-CV slow-scan drift model selection (`{rigid, slow_scan_y, slow_scan_y_quad, affine, affine_y_quad}`) cross-checked against independent SEM SE gradients.
- **Pillar 2 — Raw EDS Audit, Microstructure & Hardened Claim Guardrail (`fig2`, `fig3`, `fig6`):**
  - *Brass:* `62.3%` Cu-rich α (`Cu/(Cu+Zn)=0.719`) vs `37.7%` Zn-rich β (`0.648`, `2.7 nm` flat AFM step); inclusion (`58.1 nm` RMS) vs scratches (`22.3 nm` RMS) vs phase boundaries (`4.3 nm` RMS); `4096-ch` point spectrum (`Cu/(Cu+Zn)=0.615` → β-phase).
  - *Polymer:* **48 circular soft LDPE domains** (`median d = 0.864 µm`, circularity `0.895`, provisional `0.311×` stiffness, `0.527×` adhesion) vs **29 debris particles (`p95 = 193.4 nm`)**. **7.5 kV SE beats 15 kV SE by `3.11×` SNR and `14.82×` CNR**.
  - *Wire:* `60 µm` (`26` Nb₃Sn bundles `58.0%`, `41.2%` Cu, `0.7%` Ta rims), `20 µm` AFM (`+79.6 nm` Nb₃Sn relief step), and unregistered `700 µm` macro (`58.2%` Cu stabilizer, `139` Nb₃Sn clusters, `27.1%` Si/O/Al mount).
  - *Deny-by-Default Claim Guardrail:* a single rule table (shared verbatim by the Python copilot, the MCP server and the browser explorer) that normalizes Unicode tricks and refuses any quantitative claim the metadata cannot support — negation or question phrasing never exempts a number+unit claim. It refuses uncalibrated GPa/MPa/kPa/Pa moduli, phantom Polymer elements, 67.5-min Polymer EDS recommendations, unmeasured Wire $J_c$/$T_c$/stoichiometry, Wire BSD, and cross-experiment registrations — enforced inside the copilot, the MCP `recommend_next_scan` tool and the explorer. *Limit:* it is a transparent deterministic policy layer, not a security boundary; novel paraphrases can still evade it.
- **Pillar 3 — Active Planner, Instrument Timing & MCP Copilot (`fig4`, `fig7`):**
  - Survey score uses ONLY fast SE/4Q-BSD channels (evaluated on verified common-grid masks with fixed physics weights, no target leakage into ranking) + real FusionScope JSON timings for Brass AFM (`16.7 min`), Polymer FIRE (`33.3 min`; tapping AFM `8.3 min`), and EDS (`67.5 min`), plus clearly labeled **nominal estimates** for Wire (`30 min`).
  - Hardened JSON-RPC 2.0 MCP server (`scripts/correlatesafe_mcp.py`, 7 schema-validated tools) + multi-turn copilot wired to **live Valency MCP** (`21` citations / `20` unique works: `15` journal DOIs, `4` PubMed IDs, `2` arXiv preprints).
- **Pillar 4 — 4Q-BSD 3D Reconstruction & Pure-BSD Uncertainty (`fig5`, `fig7`):**
  - Frankot–Chellappa Poisson integration evaluated with **NaN-aware physical wavelength bands (`1.0 & 5.0 µm`)**, **cross-fitted out-of-sample (OOS) RMSE**, **same-band AFM hysteresis floors**, and **100% pure-BSD uncertainty** (`|∇BSD_comp| + |raw BSD slope|`, zero AFM pixels or fitted scalars).

---

## 3. Quantitative Results & Honest Limits

| Specimen | Alignment / Drift Fix | Mid-Band (`1.0–5.0 µm`) `r` (FC / Saved) | Full-Band OOS RMSE (FC / Saved; Mid Hyst.) | Pure-BSD Uncertainty (Top20 / Bot20 OOS Err) | Active `NormRecall@20%` `[95% CI]` vs Grid / SE | Speedup vs. Blind Random |
|---|---|---:|---:|---:|---:|---|
| **Brass** | `2.18 µm` rigid; Rigid kept | `0.78 / 0.82` | `13.4 / 12.3 nm` (`6.3 nm`) | **`2.70×`** (`14.2 / 5.3 nm`) | **`69.2%`** `[46–92%]` vs `15.4% / 61.5%` | **`3.01×`** (`3.8m` vs `11.5m`) |
| **Polymer Fine** | `4.72 µm` + `affine_y_quad` *(SEM-ref 3/4 q)* | `0.72 / 0.93` | `13.8 / 9.6 nm` (`1.8 nm`) | **`3.55×`** (`16.4 / 4.6 nm`) | **`69.2%`** `[38–92%]` vs `15.4% / 53.8%` | **`3.30×`** (`7.0m` vs `23.1m`; +`67.5m` EDS avoided) |
| **Polymer Broad** | `5.29 µm` + `slow_scan_y_quad` *(SEM-ref: `slow_scan_y`)* | `0.60 / 0.75` | `13.8 / 16.3 nm` (`0.6 nm`) | **`3.70×`** (`18.4 / 5.0 nm`) | **`92.3%`** `[62–100%]` vs `23.1% / 61.5%` | **`4.45×`** (`6.9m` vs `30.8m`; +`67.5m` EDS avoided) |
| **Nb₃Sn Wire** | `1.64 µm` EDS + `AFM60=20 µm` fix | N/A (no BSD) | N/A | N/A | **`53.8%`** `[23–69%]` vs `15.4% / 53.8%` | **`2.49×`** *(nominal timing; ties SE-only)* |

- **Honest Statistical & Physical Caveats:** Active scanning clearly outperforms Random (`20%`) and Uniform Grid (`15–23%`) on all 4 specimens; point estimates exceed SE-only on all 3 BSD specimens and tie SE-only on Wire (no BSD), while `BSD-only` ties full multimodal on Brass & Polymer Fine (`69.2%`) and paired bootstrap delta 95% CIs vs SE-only span zero on all 4 specimens (`n = 64` spatially correlated tiles; Polymer Fine/Broad lower bounds sit at `0.00`). For 4Q-BSD, fine roughness (`< 1.0 µm`) spans `r = 0.31–0.56` (FC) / `0.25–0.75` (Saved), half-image CV drops negative on Brass (`[-0.11, +0.33]`) and Broad (`[-1.40, +0.11]`), and full slope cross-fit moves Brass OOS RMSE from `13.4` to `~14.9 nm` — confirming BSD is a rapid survey & uncertainty proxy rather than a replacement for AFM metrology.
- **Verification:** **`25/25`** on our fixed copilot benchmark + a never-seen held-out paraphrase set (`21/24` adversarial refused, `1/12` benign over-refused; Python↔JS parity tested), **`174/174` passing pytest tests** (synthetic/protocol tests in CI + real-dataset end-to-end tests including strict RFC 8259 JSON and `node --check` on `docs/index.html`), reproducing 7 figures and the offline GitHub-Pages explorer in `~41 s`.
