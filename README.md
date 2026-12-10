# Which pump does the crew fix on Tuesday?

A failure-risk model for Uganda's rural water points, built for a **District
Water Officer with one repair crew**.

Uganda Christian University
`DSC8203 Data Science Lifecycle` · Advent 2026 · 
Group P `B35874_B36078`  random seed `7`


## 1. The problem in one paragraph

Uganda's national water point census records **77,048** rural supply points, of
which **17.43%** are non-functional. A district water officer commands one
repair crew that can reach roughly **10% of a district's points per planning
cycle**. So the operational problem is not estimating a national failure rate —
it is **ranking a district's own points** so the crew visits the right ones.
Everything in this repository follows from that sentence: the positive class is
failure, the hold-out is by district, and no threshold is left at 0.5.

## 2. Reproduce it

```bash
pip install -r requirements.txt

python src/collect_waterpoints.py   # ~97k rows from WPdx+ via Socrata; records a SHA-256
python src/collect_text.py          # 997 WASH documents from Europe PMC + World Bank
python src/clean.py                 # 9 logged stages -> 77,048 x 39
python src/eda.py                   # hypotheses at two units of analysis
python src/train_stat.py            # binomial GLM, cluster-robust  (~6 min)
python src/train_ml.py              # 4 models, tuning, ablation    (~15 min)
python src/nlp.py                   # corpus audit, classify, cluster, link tests
python src/evaluate.py              # cross-milestone consistency checks
python src/make_notebooks.py        # generates AND executes the 4 notebooks
python src/make_report.py           # PDF report + 15-slide deck

streamlit run app/app.py            # the prototype

python src/make_submission.py --dry-run   # list the archive, write nothing
python src/make_submission.py             # build it, if every check passes
```

`train_ml.py` takes about 25 minutes, almost all of it in the random-forest
search; everything else runs in seconds to a few minutes.

`make_submission.py` does not invent its own idea of a finished project: it
reads `evaluate.py`'s ten cross-milestone checks and refuses to package
anything if one failed, if the summary is older than the results it
summarises, if a notebook cell carries no output or a traceback, if the report
still holds a `[VERIFY]` citation, or if the access numbers are still the
placeholders. Each refusal names the command that fixes it.

No API keys are needed by any endpoint, so none exist in this repository.
Every stage is seeded from `config.RANDOM_SEED`; no module sets its own seed.

## 3. The four findings that shaped the design

All four were found **by measurement**, and each one changed the code. They are
in Part A of the report, not in a limitations appendix.

| | Finding | What it changed |
|---|---|---|
| **1** | **17 of 26 data sources report *exactly* 100% non-functional.** They are NGO repair registers, not surveys. | Scoped the study to the Ministry of Water and Environment census. Pooling them would have made `source` the dominant predictor and the model useless on an unsurveyed point. |
| **2** | Inside the census, all **three encodings of functionality agree on every row**. | The target does not depend on which field is trusted — independent corroboration of finding 1 rather than a separate problem. |
| **3** | **Technology and source are one variable.** An Afridev hand pump is on a borehole 99.8% of the time. Modelling both gave **VIF 319** and an odds ratio of 7.2 [2.8, 18.4] offset by 0.24 [0.09, 0.61]. | One combined `supply_type`: VIF **2.2**, PR-AUC **+0.03%**. The fix bought interpretability, not accuracy — and the corrected table says hand pumps carry **1.73×** the odds, not 7.2×. |
| **4** | **There is no plain `Functional` level in the census.** 97.2% of the "working" class is *Functional, needs repair*. | The model separates **total failure** from **degraded-but-working**. A point not on the work list is not a point in good repair. |

A fifth correction is worth recording because it was nearly invisible: age was
being measured from a fixed 2026 reference while every status was recorded
between 2010 and 2015, overstating age-at-observation by **15.8 years** and
reading the wear curve in the wrong range (mean 24.8 years instead of 9.1).
Sensitivity variant 1 then showed the fix is nearly **inert** for a linear age
term (+0.8% PR-AUC) — which is the honest reading, and is reported as such.

## 4. Results

Measured on **27 districts withheld entirely from training** (12,061 points,
prevalence 17.02%).

| Approach | PR-AUC | Recall at 10% capacity |
|---|---|---|
| majority class (all functional) | 0.1702 | 0.0% |
| **oldest first — a sorted spreadsheet** | **0.2175** | 14.5% |
| district base rate only | 0.2395 | 8.6% |
| **binomial GLM** | **0.3116** | **21.6%** |

The row that decides adoption is *oldest first*, because that is what the
office can already do for free. The model's real contribution is **+43%**, not
the 1.83× over chance a less careful report would headline.

At crew capacity, 1,220 visits find 443 of 2,053 broken points — **36.3%
precision against 17.0% prevalence, a 2.13× lift**. With the stated 5:1 cost of
a false negative, the cost-minimising threshold is **0.185**, not 0.5, saving
30.2% of expected cost.

Other numbers worth knowing before reading anything else:

- Cluster-robust standard errors are **2.96×** the naive ones. Treating 64,987
  points from 107 districts as independent would narrow every interval by that
  factor.
- Grouped folds disagree with one another **4.9× more** than random folds. The
  cost of the wrong splitter here is *understated uncertainty*, not an inflated
  mean.
- **3 of 19** category comparisons reverse their verdict when the district
  rather than the water point is the unit of analysis.
- The WASH corpus was tested as a predictive signal and **failed**
  (Spearman ρ = +0.04, p = 0.61). That negative result is reported as a finding.

## 5. Layout

```
src/
  config.py              one seed, one access number, every threshold, every path
  net.py                 bounded retries; detects HTML served as JSON
  collect_waterpoints.py resolves live Socrata ids; pages with $order; SHA-256
  collect_text.py        five verified queries, each total recorded; PII scrub
  clean.py               9 logged stages; failed-merge check raises
  eda.py                 Wilson intervals, Cramér's V, permutation tests
  stat_model.py          the GLM, in its own module so the pickle loads anywhere
  train_stat.py          Milestone 2: family, interaction, leakage, sensitivity
  train_ml.py            Milestone 3: 4 models, ablation, importance, deployment
  nlp.py                 Part C: audit first, then TF-IDF, classify, cluster
  evaluate.py            cross-milestone consistency; refits nothing
  make_notebooks.py      generates and executes the notebooks; audits structure
  make_report.py         PDF (Trebuchet 12pt/1.5/justified/IEEE) + 15 slides
app/app.py               the per-district work list
notebooks/               01 Part A · 02 statistical · 03 ML · 04 text + support
data/raw/                downloads + provenance.json with digests
data/processed/          the clean frame and one JSON per milestone
reports/                 the PDF, the deck, figures/
```

**The notebooks import `src/` and read `data/processed/*.json`.** They
re-implement no computation, so no number in a notebook can disagree with the
pipeline that produced it. `make_notebooks.py` fails the build if any code cell
lacks its three-part *why / what / so-what* markdown cell, because the exam
awards no marks for an output without one.

## 6. Things this project deliberately does not do

- **No accuracy figures.** 82.57% is available by predicting that everything
  works. Every headline metric is one a constant cannot win.
- **No class re-weighting.** It decalibrates the probability while barely
  moving the ranking. The imbalance is handled at the *threshold*, where the
  costs actually live.
- **No district failure-rate feature**, however predictive. Under a
  whole-district hold-out it is undefined for 27 of 27 hold-out districts.
- **No text features in the model.** Only 4.2% of the corpus names any of the
  supply technologies, and there is no join key. A text feature would still
  have produced a number, which is exactly why it would have been wrong.
- **No ranking across districts** in the app. A crew cannot cross a boundary,
  and per-district capacity stops good data attracting the budget.

## 7. Known limitations

The census was surveyed **2010–2015**, so the model is a prior over asset types
and management arrangements, not a current risk score. Failure is a status at
one moment, not a time to failure — a survival model would answer the better
question given panel data this export does not contain. 62.9% of points carry
no tariff record, so the fee-committee comparison mixes genuinely absent
arrangements with questions nobody asked. The model is **associational**:
private operators may be allocated newer points rather than manage them better.
The **5:1 cost ratio** and the **10% crew capacity** are policy choices, not
measurements; both live in `config.py` so a district can change them and re-run.

`evaluate.py` prints the full split: **8 claims measured in this repository**
and **4 that rest on reasoning or policy**, each labelled.

## 8. Data and ethics

Structured data: Water Point Data Exchange (WPdx+) via the Socrata API, filtered
to the Ministry of Water and Environment national census. Text: Europe PMC and
World Bank Documents & Reports. All openly licensed; no API key required.

**No personally identifiable data is collected, used or displayed.** The
coordinates are of public infrastructure, not households. `collect_text.py`
scrubs emails, URLs and phone numbers from every document and reports the
residual count (0 of each). The user agent identifies the client as university
coursework and carries no personal contact details.
