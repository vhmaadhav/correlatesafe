# CorrelateSafe — 2-Minute Video Walkthrough Script (Challenge 1.22)

**Target length:** `2:00` (120 seconds, ~285 words spoken)
**Screen recording setup:** Open `docs/index.html` (or `https://vhmaadhav.github.io/correlatesafe/` once published) in fullscreen browser + one terminal window ready at `/home/maadhav/.gemini/antigravity/scratch/microscopy-hackathon-3`.

---

### [0:00–0:24] Hook: Data Bugs, Stage Offsets & SEM-Confirmed AFM Piezo Creep
*Visual:* **Tab 1 — Swipe Slider** on Brass (`drag 0% → 100%`), then switch dropdown to **Polymer Fine**.
> "Hi, I'm Maadhav, solo builder of **CorrelateSafe** for Quantum Design's *Find It, Measure It* challenge. Auditing all three FusionScope datasets—Brass, PS/LDPE Polymer, and Nb₃Sn Wire—uncovered two data bugs, two large stage offsets, and nonlinear slow-scan AFM piezo creep that silently break naive multimodal AI. Dragging our Brass swipe slider fixes a **2.18-micrometer** manual alignment offset. On Polymer Fine, our **leave-one-quadrant-out cross-validated** drift model cuts out-of-sample error from **221 down to 77 nanometers** (`ZNCC 0.63 → 0.86`)—and an **SEM-SE-referenced check** (with placement from multi-channel alignment) also improves both Polymer Fine and Broad, while stiff Brass rightly stays rigid."

### [0:24–0:46] Live Proof: Click-to-Inspect Raw 2048-Ch EDS Cube
*Visual:* Click **Tab 2 (Click-to-Inspect Raw EDS)** on Polymer Fine. Click two bright cells on the `Z13_Al` grid.
> "We also never trust exported element TIFFs blindly. Click any bright tile on Polymer's `element_map_Z13_Al` map: the raw 2048-channel spectrum pops up live—a massive **1.74 keV Silicon Kα** peak from the substrate (`r = 0.921`) and **no Aluminum Kα local peak at 1.49 keV**, while 11 of 12 exported maps are phantom noise. Our spectral guardrail flags it and avoids **67.5 minutes** of wasted 15 kV EDS."

### [0:46–1:14] Honest 4Q-BSD 3D Reconstruction & Pure-BSD Uncertainty
*Visual:* Click **Tab 5 (3D AFM vs BSD & Error Budget)**. Drag the **Azimuth** slider to rotate the 3D AFM surface vs. 4Q-BSD Frankot–Chellappa surface colored by pure-BSD uncertainty, then scroll briefly to `fig7`.
> "For 4Q-BSD height prediction, we stay completely honest. Using NaN-aware physical wavelength bands and cross-fitted full-band out-of-sample RMSE, mid-band 1-to-5 micrometer 3D height reaches **r = 0.93** saved on Polymer Fine and **0.82** on Brass, while fine sub-1 micrometer roughness drops and half-image CV fails across regions. Better yet, our **100% pure-BSD uncertainty map**—using zero AFM pixels or fitted scalars—flags **2.7× to 3.7× higher out-of-sample AFM error** before you ever scan."

### [1:14–1:42] Live "Measure Here Next" Budget Slider + Deny-by-Default MCP Copilot + Valency Citations
*Visual:* Click **Tab 4 (Live Planner & Time Slider)**, click **Polymer LDPE** preset, drag the **Budget Slider (`10% → 20% → 35%`)** watching scan boxes and time estimates update; click **Refusal Trap** preset; flash terminal running `scripts/ask.py --query "Audit the raw EDS cube on Brass"`.
> "In our live planner, drag the scan-budget slider and watch FusionScope target boxes and timing estimates update live—beating Random and Uniform Grid across all four specimens (**2.49× nominal to 4.45× faster** vs. blind random) and matching or outperforming SE-only on point estimates, with honest 95% confidence intervals shown. Ask for unsupported GPa moduli, phantom elements, or Wire Jc and our deny-by-default policy layer refuses it—any number with a modulus or current unit is blocked, even if you phrase it as a negation— inside both the copilot and our runnable JSON-RPC **MCP server** (`correlatesafe-mcp`), grounded by **21 live Valency MCP citations**."

### [1:42–2:00] Proof of Rigor & Close
*Visual:* Click **Tab 7 (25-Prompt Eval)** and **Tab 6** showing Brass α/β, 48 LDPE domains (`14.8×` 7.5 kV CNR), and Wire across 20 / 60 / 700 µm.
> "CorrelateSafe passes **174 automated unit, synthetic ground-truth, strict JSON, and `node --check` tests**, reproduces all seven publication figures and this offline GitHub-Pages explorer in **41 seconds**, and puts scientific verification first. Thank you!"
