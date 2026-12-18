# CorrelateSafe — Physics-Verified Correlative Microscopy Copilot & Active Measurement Planner

**Microscopy Hackathon 3 — Challenge 1.22 (Quantum Design USA: *Find It, Measure It: AI-Guided Correlative Microscopy*)**
**Solo Student Submission:** Maadhav V H (`vhmaadhav.com`)

[![CorrelateSafe CI](https://github.com/vhmaadhav/correlatesafe/actions/workflows/ci.yml/badge.svg)](https://github.com/vhmaadhav/correlatesafe/actions/workflows/ci.yml)

> **Core Thesis:** Before predicting height or recommending follow-up scans across correlative **SEM + 4Q-BSD + AFM/FIRE + EDS** datasets, an AI microscope copilot must **verify cross-modal alignment & slow-scan AFM piezo creep, verify raw 2048-channel X-ray spectra, quantify pure-BSD uncertainty honestly, and enforce deterministic metadata guardrails** — turning rapid survey scans into **2.49× (nom.)–4.45× faster** hotspot discovery vs. blind random scanning while avoiding **67.5 min** of substrate-dominated Polymer EDS.

---

## Six Verified Findings & Engineering Contributions (All 3 Quantum Design Datasets)

| Pillar / Capability | Verified Result on Real FusionScope Data |
|---|---|
| **1. Automated Alignment + Match/Reject Gate + Scale Audit** | **5/5 true pairs ACCEPTED, 2/2 negative controls REFUSED.** Catches **2 data/export bugs** (Polymer `element_map_Z13_Al.tif` = raw `Si Kα`, `r = 0.921`; Wire `AFM60` mislabeled `60 µm` when true FOV is `20 µm`, `ZNCC = 0.974`) and **2 large stage offsets** (Brass `2.18 µm` manual AFM offset; Polymer `4.72 / 5.29 µm` nominal stage offsets; Wire `1.64 µm` EDS shift). Refuses Brass separate survey (`~290 µm` away) and `Wire11 700 µm ↔ Wire10 60 µm`. |
| **2. LOQO-CV Non-Rigid Slow-Scan AFM Drift (SEM-SE-Referenced Check)** | Strict **leave-one-quadrant-out CV** models `0.25 Hz` (`33.3 min`) FIRE slow-scan piezo/thermal creep: **Polymer Fine (`affine_y_quad`)** cuts out-of-sample error **`221.4 → 76.7 nm`** (`ZNCC 0.634 → 0.857`, peak modeled `737 nm`) and **Polymer Broad (`slow_scan_y_quad`)** cuts error **`252.4 → 116.2 nm`** (`ZNCC 0.524 → 0.643`, peak `375 nm`). **SEM-SE-referenced check** (initial placement from multi-channel alignment; model selection shares the 4 LOQO folds, with nested selection shifting scores by ~0.02 and still passing): Polymer Fine (`0.524 → 0.657`, `3/4` quadrants) and Polymer Broad (`0.176 → 0.323`, `slow_scan_y`, `4/4` quadrants) both improve against SEM SE gradients. Stiff metallic **Brass (`0.5 Hz`, `16.7 min`)** rightly **keeps Rigid**. |
| **3. Raw 2048-Ch EDS Spectral Cube Verification** | Clean sideband Bremsstrahlung subtraction proves Polymer's `Z13_Al` correlates `r = 0.921` with raw **Si Kα (`1.74 keV`)** (`Z14_Si` is noise `r = -0.011`; `11/12` maps are phantom noise; `Al Kα` has no local maximum, with counts sitting on the Si Kα tail), blocking **4,050 s (67.5 min)** substrate-dominated 15 kV EDS. Brass confirms `Cu` (`eds_cu_native → Cu_La r = 0.860`) and `Zn` (`Zn_Ka/Kb` confirmed, `Zn_La` `CONFIRMED_OVERLAPPED`, `eds_zn_native → Zn_Ka r = 0.706`, `4,050 s`). |
| **4. Honest 4Q-BSD 3D Photometric Stereo & Pure-BSD Uncertainty** | NaN-aware physical wavelength band-pass (`1.0 & 5.0 µm`): mid-band (`1.0–5.0 µm`) 3D height reaches **`r = 0.82` saved / `0.78` FC** on Brass, **`r = 0.93` saved / `0.72` FC** on Polymer Fine, and **`r = 0.75` saved / `0.60` FC** on Polymer Broad; full-band cross-fitted **out-of-sample (OOS) RMSE** is `12.3 / 13.4 nm` (Brass), `9.6 / 13.8 nm` (Polymer Fine), and `16.3 / 13.8 nm` (Polymer Broad; note full slope cross-fit moves Brass to ~`14.9 nm`). Honest limits: fine `< 1.0 µm` spans `r = 0.31–0.56` (FC) / `0.25–0.75` (Saved), half-image CV drops negative on Brass (`[-0.11, +0.33]`) & Broad (`[-1.40, +0.11]`), and full-overlap slope $R^2$ is an optimistic upper bound where BSD guided alignment. **100% pure-BSD uncertainty** (zero AFM pixels or fitted scalars) flags **`2.70×` (Brass), `3.55×` (Polymer Fine), and `3.70×` (Polymer Broad)** higher OOS AFM error pre-scan (`n = 3` BSD specimens). |
| **5. Active Planner, Instrument Time Model & Modality Ablations** | Uses exact FusionScope JSON scan times for Brass AFM (`1,000 s`), Polymer FIRE (`2,000 s`; tapping AFM `500 s`), and EDS (`4,050 s`), plus clearly labeled **nominal estimates** for Wire (`1,800 s` EDS/AFM, `30 s` SE). At 20% scan budget, `NormRecall@20%` is **`92.3%` (Polymer Broad, `4.45×` vs random), `69.2%` (Polymer Fine, `3.30×`), `69.2%` (Brass, `3.01×`), and `53.8%` (Wire SE-only, `2.49×` nominal)** — clearly beating Random (`20%`) and Uniform Grid (`15–23%`) on all 4 specimens. Point estimates beat SE-only on all 3 BSD specimens and tie on Wire (`53.8% vs 53.8%`), while `BSD-only` ties full multimodal on Brass & Polymer Fine (`69.2%`) and full multimodal leads on Polymer Broad (`92.3% vs 84.6%`); paired bootstrap delta 95% CIs vs SE-only are wide (`n = 64` spatially correlated tiles) and span zero (`Brass [-0.08, +0.23]`, `Polymer Fine [0.00, +0.31]`, `Polymer Broad [0.00, +0.54]`, `Wire [-0.23, +0.15]`). |
| **6. Hardened MCP Server, Copilot & Live Valency MCP** | Zero-dependency JSON-RPC 2.0 stdio MCP server (`scripts/correlatesafe_mcp.py`, UTF-8/recursion-hardened, strict int/enum validation, protocol negotiation `2024-11-05..2025-11-25`, 7 tools, refused queries directly gated to `recommendations=[]`) + multi-turn copilot + **21 live Valency MCP citations** (`20` unique works: `15` journal DOIs, `4` PubMed IDs, `2` arXiv preprints). Claim guardrail is a **deterministic, deny-by-default policy layer** (one rule table shared by Python, MCP and the browser): any number with a modulus/stress unit, Jc/Tc value, or calibrated composition is refused, unconfirmed elements are refused, and negation never exempts a quantitative claim. Passes **`25/25`** on our copilot benchmark plus a held-out paraphrase corpus; it is a transparent rule layer, **not a security boundary**, and novel paraphrases can still slip through. On a never-seen held-out set it refuses `21/24` adversarial claims and wrongly refuses `1/12` legitimate questions. Also passes **`174/174` pytest tests** (strict RFC 8259 JSON + `node --check` on `docs/index.html`). |

---

## Interactive Web App (GitHub Pages Ready — Verified `node --check` Clean)

Open **`docs/index.html`** (or `outputs/correlatesafe_explorer.html`) directly in any browser — 100% offline, zero server required:
1. **Tab 1 — Alignment, Drift & Swipe Slider:** Drag Before/After overlays (Brass, Polymer Fine, Wire 60 µm) + LOQO-CV drift table.
2. **Tab 2 — Click-to-Inspect Raw 2048-Ch EDS Cube:** Click any tile on Polymer Fine's `Z13_Al` map and watch the raw spectrum display **1.74 keV Si Kα** with **no Al Kα local peak at 1.49 keV** (counts sit on the Si Kα low-energy tail).
3. **Tab 3 — Contrast Attribution & Deny-by-Default Claim Verifier** (*Rakshak-Edge* policy layer).
4. **Tab 4 — Live "Measure Here Next" Planner + `5%–50%` Scan Budget Slider:** Plain-language query bar + live scan boxes, empirical recall with 95% CI, instrument time estimates, modality ablations, and live Valency MCP citations.
5. **Tab 5 — Interactive Rotatable 3D Surface Viewer:** Rotate/tilt **True AFM 3D** vs. **4Q-BSD Frankot–Chellappa 3D colored by Pure-BSD Uncertainty** + `fig5` & `fig7`.
6. **Tab 6 — Microstructure, 4096-Ch Point Spectrum, Multi-kV SEM & 700 µm Wire:** Brass α/β (`62.3% / 37.7%`), Polymer **48 circular soft LDPE domains** (`d = 0.86 µm`, `0.31×` provisional stiffness) vs **29 debris particles** + **7.5 kV beats 15 kV SE by `3.11×` SNR and `14.82×` CNR**, and Wire across 20 / 60 / 700 µm (`+79.6 nm` Nb₃Sn relief step, `139` macro clusters in unregistered `Wire11`).
7. **Tab 7 — Runnable MCP Server & 25-Prompt Evaluation Scorecard.**

---

## Quickstart & Reproducibility

```bash
# 1. Install in editable mode
uv venv .venv --python 3.13
uv pip install -e . pytest

# 2. (Optional) Sync live Valency MCP citations (token stays gitignored in .env)
printf 'VALENCY_TOKEN=%s\n' "<your-token>" > .env && chmod 600 .env
.venv/bin/python scripts/sync_valency.py

# 3. Reproduce the full 8-stage pipeline (~40 s -> strict JSON + 7 figures + offline HTML & docs/index.html)
.venv/bin/python scripts/run_all.py

# 4. Run all tests (synthetic/protocol/paraphrase tests + real FusionScope end-to-end tests)
.venv/bin/pytest -v

# 5. Query the multi-turn MCP-backed microscope copilot (auto-infers specimen when --sample omitted)
.venv/bin/python scripts/ask.py --query "Find Cu-rich regions with notable surface relief on Brass" --live-valency
.venv/bin/python scripts/ask.py --interactive --sample polymer_fine --live-valency

# 6. Launch the hardened MCP stdio server (JSON-RPC 2.0)
.venv/bin/python scripts/correlatesafe_mcp.py
```

### Data Policy & Repository Hygiene
- Raw Quantum Design dataset files (`data/`, `*.tif`, `*.npy`, `*.fsexp`, `*.zip`), local secrets (`.env`), and private strategy notes (`_private_notes/`) are strictly gitignored and excluded from the repository. Place unpacked Challenge 1.22 archives under `data/{brass,polymer,wire}/` to rerun `scripts/run_all.py`.
- All synthetic ground-truth physics, spectral, MCP, and guardrail tests in `tests/test_synthetic_physics.py` run cleanly with zero raw data (verified automatically via GitHub Actions CI).
