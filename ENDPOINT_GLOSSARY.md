# Bioactivity Endpoint Glossary: Definitions, Calculation, Interpretation & Limitations

Reference document for the 7 endpoint types in this dataset. Written to
explain *why* they behave differently statistically (as seen in
`EDA_BY_ENDPOINT_REPORT.md`) and what that means for modeling them.

---

## IC50 — Half-Maximal Inhibitory Concentration

**What it measures:** The concentration of a compound required to reduce
a biological or biochemical activity (enzyme activity, receptor binding,
cell viability/proliferation) by 50%, relative to an uninhibited control.

**How it's calculated:** A compound is tested at a range of
concentrations; the resulting response (e.g., % enzyme activity remaining)
is fit to a four-parameter logistic (sigmoidal dose-response / Hill)
curve:

```
Response = Bottom + (Top - Bottom) / (1 + 10^((log(IC50) - log[C]) × HillSlope))
```

IC50 is the concentration `[C]` at the curve's inflection point (50%
between Top and Bottom).

**What it tells you:** A practical, empirical measure of "how much
compound do I need to see a functional effect" — directly relevant to
screening and lead optimization.

**Limitations:**
- **Assay-dependent, not a fundamental constant.** IC50 shifts with
  substrate/ligand concentration used in the assay (per the
  Cheng-Prusoff relationship, below) — an IC50 measured in one lab's
  assay conditions is not directly comparable to another lab's IC50 for
  the same compound/target unless conditions match.
  Cheng-Prusoff: `Ki = IC50 / (1 + [S]/Km)` for competitive inhibition.
- Conflates binding affinity with functional/mechanistic effects
  (e.g., a non-competitive or allosteric inhibitor doesn't follow the
  same relationship).
- Curve quality varies — poorly defined top/bottom asymptotes (compound
  didn't reach full inhibition in the tested range) produce unreliable
  IC50 estimates, often silently reported without a confidence interval.

**Key challenge for this project:** IC50 is the most heterogeneous
endpoint by assay type (enzymatic, cell-based, whole-organism — e.g.
*Plasmodium falciparum* growth inhibition alongside isolated-enzyme
assays), which is real biological/assay diversity baked into a single
numeric column.

---

## EC50 — Half-Maximal Effective Concentration

**What it measures:** The concentration of an agonist/activator required
to produce 50% of its own maximal achievable response in a functional
assay (e.g., receptor activation, reporter-gene induction, viral
replication inhibition when used to describe antiviral potency).

**How it's calculated:** Same sigmoidal curve-fitting as IC50, but for a
stimulatory rather than inhibitory response.

**What it tells you:** Combines two things you often actually want to
separate — **affinity** (how tightly the compound binds) and **efficacy**
(how strongly it activates the target once bound). Two compounds with
identical EC50 can have very different affinity/efficacy breakdowns.

**Limitations:**
- Confounds affinity and efficacy — teasing them apart requires
  additional experiments (e.g., an operational model of agonism, or
  comparing to a full agonist reference).
- **Receptor reserve / signal amplification** effects mean EC50 in a
  cell-based assay can be much lower (more potent-looking) than the
  compound's true binding Kd, because downstream amplification lets
  partial receptor occupancy produce a maximal response.
- Highly dependent on cell system, receptor expression level, and assay
  readout — the same compound can show very different EC50s across cell
  lines.

**In this dataset:** EC50 was the most target-concentrated of the
well-powered endpoints (top-5 targets = 26.5% of measurements), largely
melanocortin receptors (MC1R/MC3R/MC4R/MC5R) and Hepatitis C virus
replicon assays — a related-target cluster rather than broad diversity.

---

## Ki — Inhibition Constant

**What it measures:** The true equilibrium binding affinity of an
inhibitor for its target, in direct competition with a substrate or
reference ligand — a more fundamental, assay-condition-independent
parameter than IC50.

**How it's calculated:** Either (a) directly from a competition-binding
experiment (e.g., radioligand displacement) fit to a one- or two-site
competition model, or (b) derived from an IC50 via the Cheng-Prusoff
equation once Km and substrate concentration are known.

**What it tells you:** A cleaner measure of binding affinity, in theory
comparable across labs/assays (unlike IC50) since it's normalized for
substrate concentration.

**Limitations:**
- Still assumes simple competitive binding — invalid for allosteric or
  irreversible inhibitors, which don't have a well-defined Ki in the
  classical sense.
- Requires knowing Km and substrate concentration accurately when derived
  from IC50 (error propagates directly).
- Radioligand competition assays have their own artifacts (nonspecific
  binding subtraction, ligand depletion at high receptor concentrations).

**In this dataset:** Ki had the most symmetric, well-behaved potency
distribution (skew ≈ 0.04) of any endpoint — consistent with it being the
"cleanest" biophysical measurement, and likely contributed to Ki
producing some of the strongest models (e.g., MC1R R²=0.73).

---

## Kd — Dissociation Constant

**What it measures:** The equilibrium binding affinity of a ligand
*directly* for its target: `Kd = [Ligand][Receptor] / [Complex]` at
equilibrium. Lower Kd = tighter binding.

**How it's calculated:** Direct biophysical binding methods — saturation
radioligand binding, surface plasmon resonance (SPR), isothermal
titration calorimetry (ITC), or fluorescence polarization — rather than
a competition/functional assay.

**What it tells you:** The most direct, mechanism-agnostic measure of
"how tightly does this compound stick to its target," independent of any
downstream functional consequence.

**Limitations:**
- Different biophysical methods (SPR vs ITC vs radioligand) can give
  meaningfully different Kd values for the same pair due to different
  underlying assumptions and sensitivity to protein immobilization,
  aggregation, or non-1:1 stoichiometry.
- Doesn't tell you anything about functional consequence — a compound
  can bind tightly (low Kd) and be biologically inert (e.g., a
  non-functional binder or a compound with poor cell permeability that
  never reaches an intracellular target in a cell-based context).

**In this dataset:** Kd had the most unique targets (711) relative to its
measurement count (3,706) of any modeled endpoint — a "long tail within
the long tail," meaning very little data per target even where a target
has some Kd data at all.

---

## Potency

**What it (nominally) measures:** Used generically in this dataset as a
catch-all label — not a single standardized experimental readout the way
IC50/EC50/Ki/Kd are. In HTS/aggregated datasets, "Potency" often means an
AC50-like value from a screening campaign, or a value reported when the
precise assay format (inhibition vs activation) wasn't captured in the
source.

**How it's calculated:** Ambiguous by construction — could be an IC50
equivalent, EC50 equivalent, or a phenotypic/functional screening
readout, depending on the underlying assay, without that distinction
being preserved in the label.

**What it tells you / limitations:** This ambiguity is not a minor
caveat — it's the dominant limitation. The EDA showed Potency values are
~250x weaker on average, far less variable, far more right-skewed, and
concentrated in fewer targets than the other four endpoints — a strong
statistical signature of a **mixed-mechanism, mixed-assay label**, not a
single coherent measurement type. This directly explains why
Potency-labeled models performed far worse (median CV R²≈0.04) than
IC50/EC50/Ki/Kd models: the model is being asked to fit a target variable
that isn't measuring one consistent thing.

**Key challenge:** Without access to the underlying assay metadata behind
each "Potency" record, there's no reliable way to disambiguate or
stratify it further — this is a data-provenance gap, not something
fixable with better modeling.

---

## Activity

**What it measures:** Typically a single-point or qualitative readout —
e.g., percent inhibition/activation at one fixed screening concentration,
or a binary active/inactive call — rather than a full dose-response curve.

**How it's calculated:** No curve-fitting; usually just the raw response
at one tested concentration, sometimes normalized against a positive/
negative control.

**What it tells you:** A coarse screening signal — useful for triage
("is this compound worth following up") but not a quantitative potency
value.

**Limitations:**
- No information about the shape of the dose-response relationship — a
  compound active at the tested concentration could have any IC50 below
  that concentration.
- Highly threshold-dependent — small assay noise near the active/inactive
  cutoff produces large classification instability.
- Not convertible to pX / log-molar scale in a way that's comparable to
  the curve-fit endpoints, which is why it was excluded from
  quantitative modeling here.

**In this dataset:** Only 91 measurements, 81% from just 5 targets — a
handful of screening campaigns, not a broad dataset; appropriately
excluded from per-target modeling.

---

## DC50 — Half-Maximal Degradation Concentration

**What it measures:** Specific to targeted protein degraders (PROTACs,
molecular glues) — the concentration required to degrade 50% of the
target protein's cellular pool, typically measured by Western blot,
mass-spec proteomics, or a reporter-tagged degradation assay.

**How it's calculated:** Cells are treated with the degrader across a
concentration range for a fixed time; remaining target protein level is
quantified and fit to a dose-response curve, analogous to IC50 fitting,
but for protein abundance rather than activity.

**What it tells you:** A fundamentally different, multi-step
pharmacological process compared to simple binding/inhibition: ternary
complex formation (degrader–target–E3 ligase), ubiquitination, and
proteasomal degradation must all occur. DC50 is therefore a composite
readout of binding affinity for **two** proteins (target + E3 ligase)
plus cellular degradation machinery efficiency — not a single binding
event.

**Limitations:**
- **Strongly time-dependent** — unlike equilibrium binding constants
  (Kd/Ki), degradation is a kinetic, catalytic process, so DC50 depends
  heavily on the timepoint chosen (e.g., 4h vs 24h post-treatment can give
  very different DC50s for the same compound).
- Usually reported alongside Dmax (maximum degradation achieved) —
  DC50 alone can be misleading if Dmax is low (a compound can have an
  impressively low DC50 but only ever degrade, say, 30% of the target).
  This dataset does not appear to capture Dmax alongside DC50.
- The "hook effect" (paradoxically reduced degradation at very high
  concentrations, due to unproductive binary complexes outcompeting the
  productive ternary complex) means the dose-response curve for
  degraders is sometimes non-monotonic — a standard 4-parameter logistic
  fit can be a poor model of the true relationship.

**In this dataset:** Only 13 measurements — far too few to model, and
mechanistically distinct enough from the other 6 endpoints that pooling
it with them would be a clear conceptual error even with more data.

---

## Cross-cutting challenges for modeling any of these endpoints together

1. **Units and scale normalization.** All values here were assumed to be
   in nM and converted to pX = 9 − log10(nM) for modeling — verify this
   assumption against source data; if some records use µM or M, this
   silently shifts predictions by orders of magnitude.
2. **Cross-assay, cross-lab heterogeneity.** Even within one endpoint
   type (e.g., IC50), values pooled from many labs/publications reflect
   different assay conditions, reagent batches, and curve-fitting
   conventions — a known, largely irreducible source of noise in any
   literature-aggregated bioactivity dataset (this one included).
3. **Right-censored/out-of-range values.** Compounds tested but showing
   no effect within the assay's concentration window are often reported
   as "IC50 > 100 µM" or simply omitted — both cases bias the observed
   distribution toward more potent compounds than the true population
   tested (survivorship-style bias).
4. **Curve-fit quality is rarely propagated.** A dataset column of IC50
   values treats a well-defined sigmoidal fit and a barely-converged,
   high-uncertainty fit as equally reliable numbers — there's no
   confidence interval or R² of the original dose-response fit available
   here to weight or filter on.
5. **Mechanistic non-comparability across endpoint types.** As detailed
   above, IC50/EC50/Ki/Kd/Potency/Activity/DC50 are not interchangeable
   or even reliably convertible into each other without assay-specific
   parameters (Km, receptor reserve, degradation kinetics) that usually
   aren't available in an aggregated dataset like this one — which is
   the core justification for building **separate per-endpoint,
   per-target models** rather than one pooled model, as was done
   throughout this project.
