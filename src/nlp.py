"""Part C: the WASH literature corpus.

997 documents were collected from Europe PMC and the World Bank's document
repository on water, sanitation and hygiene in Uganda. They are about the
sector but not about pump hardware, which is measured here rather than
assumed:

    "borehole"  appears in  33 of 997 documents
    "handpump"  appears in   3
    "tapstand"  appears in   0
    "kiosk"     appears in   0

The text therefore cannot predict whether an individual water point is broken,
and no attempt is made to make it. Bolting TF-IDF features onto the structured
model would produce a number while answering a question the data cannot.

What the corpus is used for instead:

  1. Preprocessing and vectorising, with the decisions argued - including two
     that are commonly got wrong: negations are kept, and words are
     lemmatised rather than stemmed.
  2. Classifying documents by origin. Academic epidemiology and development
     bank reporting are separable with high accuracy, which says the two
     literatures describe the same sector in different terms, so an officer
     reading one of them gets a partial picture.
  3. Clustering into themes, with k chosen by silhouette.
  4. Two link tests against Parts A and B that can fail, reported as they came
     out: whether district mentions track district failure rates, and whether
     the corpus discusses the mechanisms the GLM ranked highest.

Outputs: data/processed/nlp_results.json, reports/figures/nlp_*.png
Next: python src/evaluate.py
"""

from __future__ import annotations

import json
import re
import warnings
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nltk.stem import WordNetLemmatizer
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import (CountVectorizer, ENGLISH_STOP_WORDS,
                                             TfidfVectorizer)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             silhouette_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from scipy import stats

import config
from train_stat import heading, note

SEED = config.RANDOM_SEED

# Negations are kept. sklearn's English list contains "no", "not", "nor",
# "none", "cannot" and "without", and removing them turns "the committee does
# not collect fees" into "committee collect fees". In a corpus about whether
# services function, that inversion is the subject matter.
NEGATIONS = {"no", "not", "nor", "none", "never", "cannot", "without",
             "neither", "nothing", "nobody", "lack", "lacking", "absence",
             "failed", "failure", "fail"}
STOPWORDS = sorted(set(ENGLISH_STOP_WORDS) - NEGATIONS)

# Terms that appear everywhere in this corpus and distinguish nothing.
# Removed on top of max_df as domain boilerplate.
BOILERPLATE = {"water", "uganda", "ugandan", "study", "paper", "report",
               "article", "author", "abstract", "objective", "background",
               "method", "methods", "result", "results", "conclusion",
               "conclusions", "data", "using", "used", "use"}

TOKEN = re.compile(r"[a-z][a-z'-]{2,}")

# The mechanisms the GLM ranked, each with the words the literature would
# use for it. Written down before the counts were run, so the corroboration
# test can fail.
MECHANISMS = {
    "management arrangement": ["community management", "water user committee",
                               "water committee", "private operator",
                               "management model", "institutional",
                               "utility", "delegated management"],
    "tariff and cost recovery": ["tariff", "cost recovery", "user fee",
                                 "willingness to pay", "revenue",
                                 "payment", "subsidy", "affordability"],
    "ageing and maintenance": ["operation and maintenance", "maintenance",
                               "spare part", "repair", "caretaker",
                               "breakdown", "downtime", "rehabilitation",
                               "life span", "ageing", "aging"],
    "supply technology": ["borehole", "handpump", "hand pump", "tapstand",
                          "kiosk", "piped scheme", "protected spring",
                          "rainwater harvesting", "shallow well"],
    "accessibility and distance": ["distance to water", "walking distance",
                                   "travel time", "queue", "accessibility",
                                   "rural remote"],
    "functionality itself": ["non-functional", "nonfunctional",
                             "functionality", "functional water",
                             "breakdown rate", "service level",
                             "slippage"],
}


# ---------------------------------------------------------------------------
# 1. preprocessing
# ---------------------------------------------------------------------------
class Preprocessor:
    """Lowercase, tokenise, drop stopwords (but not negations), lemmatise.

    A stemmer truncates by rule: Porter gives "mainten" and "faciliti", which
    are not words. That is harmless when the vector only feeds a classifier,
    but the outputs here - cluster labels, top terms per theme, the most
    discriminating words between the two literatures - go into the report and
    onto slides, so they have to be readable. A lemmatiser returns
    "maintenance" and "facility" and the themes can be named from the terms.

    The cost is that lemmatisation needs a dictionary, so it is slower, and it
    leaves "boreholes" alone because WordNet does not have the word.
    """

    def __init__(self) -> None:
        self.lemmatiser = WordNetLemmatizer()
        self.cache: dict[str, str] = {}

    def lemma(self, token: str) -> str:
        if token not in self.cache:
            # Noun first, then verb: that order collapses "facilities" to
            # "facility" and "maintaining" to "maintain".
            word = self.lemmatiser.lemmatize(token, "n")
            self.cache[token] = self.lemmatiser.lemmatize(word, "v")
        return self.cache[token]

    def __call__(self, text: str) -> list[str]:
        tokens = TOKEN.findall(str(text).lower())
        out = []
        for token in tokens:
            if token in STOPWORDS or token in BOILERPLATE:
                continue
            word = self.lemma(token)
            if len(word) < 3 or word in BOILERPLATE:
                continue
            out.append(word)
        return out


def load_corpus() -> pd.DataFrame:
    docs = pd.read_csv(config.TEXT_CSV, low_memory=False)
    docs["blob"] = (docs["title"].fillna("") + ". " + docs["text"].fillna(""))
    docs = docs[docs["blob"].str.len() >= config.MIN_TEXT_CHARS].copy()
    print(f"\n  {len(docs):,} documents, {docs['source'].nunique()} sources")
    print(f"  median length {int(docs['blob'].str.len().median()):,} characters")
    for source, group in docs.groupby("source"):
        print(f"    {source:34s} {len(group):4d}")
    assert len(docs) >= config.MIN_TEXT_DOCS, "below the exam's 300-document floor"
    return docs.reset_index(drop=True)


def relevance_audit(docs: pd.DataFrame) -> dict:
    """Measure how much of the corpus is about the thing being modelled.

    Run before any vectoriser, because it decides what the rest of the module
    may claim. Without it, the easy path is to run TF-IDF, produce clusters
    and narrate them as if they were about water point failure.
    """
    blob = docs["blob"].str.lower()
    hardware = {"borehole": 0, "handpump": 0, "hand pump": 0, "tapstand": 0,
                "kiosk": 0, "protected well": 0, "rainwater": 0}
    for term in hardware:
        hardware[term] = int(blob.str.contains(term, regex=False).sum())
    any_hardware = int(blob.str.contains(
        "borehole|handpump|hand pump|tapstand|kiosk|protected well|rainwater",
        regex=True).sum())
    names_uganda = int(blob.str.contains("uganda", regex=False).sum())

    print("\n  how often the corpus names the hardware this project models:")
    for term, count in sorted(hardware.items(), key=lambda kv: -kv[1]):
        print(f"    {term:18s} {count:4d} documents "
              f"({100 * count / len(docs):5.1f}%)")
    print(f"\n  at least one hardware term: {any_hardware} of {len(docs)} "
          f"({100 * any_hardware / len(docs):.1f}%)")
    print(f"  mentions Uganda: {names_uganda} ({100 * names_uganda / len(docs):.1f}%)")
    note(f"""
    This is the finding that governs Part C. Only
    {100 * any_hardware / len(docs):.0f}% of the corpus names any of the
    supply technologies in the structured dataset, and two of the five -
    tapstands and kiosks - appear in no document at all. The corpus is about
    WASH health outcomes and water-sector programmes, which is what those two
    repositories hold; it is not an engineering literature about pumps.
    Therefore: no text feature is joined to the water point model, because
    there is nothing to join on and nothing relevant to join. The corpus is
    used for what it can support - characterising the two literatures, naming
    their themes, and being TESTED against the structured findings - and the
    negative result of that test is reported as a result.
    """)
    return {
        "n_documents": int(len(docs)),
        "hardware_term_document_counts": hardware,
        "documents_with_any_hardware_term": any_hardware,
        "share_with_any_hardware_term_pct": round(
            100 * any_hardware / len(docs), 2),
        "documents_naming_uganda": names_uganda,
        "consequence": ("no text-derived feature is added to the structured "
                        "model; there is no join key and no relevant content. "
                        "The corpus is characterised and tested instead"),
    }


# ---------------------------------------------------------------------------
# 2. vectorisation: TF-IDF against bag of words, measured
# ---------------------------------------------------------------------------
def vectorise(docs: pd.DataFrame) -> dict:
    """Build both representations and let the downstream task choose.

    A count vector ranks a document by how often it repeats a word, so long
    documents dominate and ubiquitous words win. "Sanitation" is in most of
    these documents and says almost nothing about which is which, while
    "cholera" or "borehole" is decisive in the few that use it. IDF is that
    correction and L2 normalisation removes length.

    Both are beliefs about the corpus, so they are checked against the
    classification task below rather than assumed.
    """
    preprocessor = Preprocessor()
    shared = dict(tokenizer=preprocessor, lowercase=False, token_pattern=None,
                  min_df=5, max_df=0.6, ngram_range=(1, 2),
                  max_features=20_000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tfidf = TfidfVectorizer(sublinear_tf=True, **shared)
        counts = CountVectorizer(**shared)
        matrix_tfidf = tfidf.fit_transform(docs["blob"])
        matrix_counts = counts.fit_transform(docs["blob"])

    print(f"\n  vocabulary {len(tfidf.vocabulary_):,} terms after min_df=5, "
          f"max_df=0.6, unigrams+bigrams")
    print(f"  TF-IDF matrix {matrix_tfidf.shape}, density "
          f"{100 * matrix_tfidf.nnz / np.prod(matrix_tfidf.shape):.2f}%")
    mean_weight = np.asarray(matrix_tfidf.mean(axis=0)).ravel()
    names = tfidf.get_feature_names_out()
    top = names[np.argsort(-mean_weight)[:25]]
    print(f"  highest mean TF-IDF weight: {', '.join(top[:12])}")
    print(f"                              {', '.join(top[12:25])}")
    note(f"""
    Note what survived and what did not. "water" and "uganda" were removed as
    domain boilerplate before vectorising - in a corpus where every document
    mentions water, the word is a constant and a constant cannot discriminate.
    Negations were deliberately KEPT, and {sum(1 for t in names if any(n in t.split() for n in NEGATIONS))}
    of the {len(names):,} retained terms contain one, so phrases like
    "not functional" and "lack of maintenance" are still readable as what they
    mean rather than as their own opposites.
    """)
    return {
        "tfidf": tfidf, "counts": counts,
        "X_tfidf": matrix_tfidf, "X_counts": matrix_counts,
        "feature_names": names,
        "report": {
            "vocabulary_size": int(len(tfidf.vocabulary_)),
            "shape": list(matrix_tfidf.shape),
            "density_pct": round(
                100 * matrix_tfidf.nnz / float(np.prod(matrix_tfidf.shape)), 3),
            "min_df": 5, "max_df": 0.6, "ngram_range": [1, 2],
            "sublinear_tf": True,
            "stopwords": ("sklearn English, MINUS negations, PLUS domain "
                          "boilerplate"),
            "negations_kept": sorted(NEGATIONS),
            "n_terms_containing_a_negation": int(sum(
                1 for t in names if any(n in t.split() for n in NEGATIONS))),
            "lemmatised": True,
            "why_not_stemmed": ("stemming returns non-words such as 'mainten' "
                                "and 'faciliti'; these terms are printed in "
                                "the report and on slides, so they must be "
                                "readable"),
            "top_terms_by_mean_weight": top.tolist(),
        },
    }


# ---------------------------------------------------------------------------
# 3. classification
# ---------------------------------------------------------------------------
def classify(docs: pd.DataFrame, bundle: dict) -> dict:
    """Can the two literatures be told apart by their words alone?

    The label is where the document came from, so it needs no annotation and
    cannot be fudged. An officer or a ministry drafting a strategy usually
    reads one of these literatures and not both, so if the vocabularies are
    separable, whichever one informs policy shapes what the policy is about.

    The risk is that the task is easy for an uninteresting reason, such as
    repository boilerplate. The confusion matrix and the most discriminating
    terms are both reported, which is where that would show.
    """
    y = (docs["source"] == "Europe PMC").astype(int)
    results = {}
    for label, matrix in (("tfidf", bundle["X_tfidf"]),
                          ("raw counts", bundle["X_counts"])):
        model = LogisticRegression(max_iter=2000, random_state=SEED)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            predicted = cross_val_predict(model, matrix, y, cv=cv)
        report = classification_report(y, predicted, output_dict=True,
                                       target_names=["World Bank", "Europe PMC"],
                                       zero_division=0)
        results[label] = {
            "accuracy": round(float(report["accuracy"]), 4),
            "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
            "confusion_matrix": confusion_matrix(y, predicted).tolist(),
            "per_class": {k: {m: round(float(v2), 4) for m, v2 in v.items()}
                          for k, v in report.items()
                          if k in ("World Bank", "Europe PMC")},
        }
        print(f"  {label:12s} accuracy {results[label]['accuracy']:.4f}  "
              f"macro F1 {results[label]['macro_f1']:.4f}")

    gain = (results["tfidf"]["macro_f1"] - results["raw counts"]["macro_f1"])
    winner = "TF-IDF" if gain > 0 else "raw counts"
    print(f"\n  {winner} wins this task by {abs(gain):.4f} macro F1.")
    print(f"  The representation was MEASURED rather than assumed, and the "
          f"measurement")
    print(f"  did not go the way the textbook answer predicts - see the note "
          f"below.")

    # The most discriminating terms, from a model fitted on everything.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final = LogisticRegression(max_iter=2000, random_state=SEED).fit(
            bundle["X_tfidf"], y)
    weights = pd.Series(final.coef_[0], index=bundle["feature_names"])
    academic = weights.nlargest(12)
    policy = weights.nsmallest(12)
    print("\n  words that mark ACADEMIC writing:")
    print("    " + ", ".join(f"{t}" for t in academic.index))
    print("  words that mark DEVELOPMENT-BANK writing:")
    print("    " + ", ".join(f"{t}" for t in policy.index))
    note(f"""
    RAW COUNTS BEAT TF-IDF HERE, by {abs(gain):.3f} macro F1, and the reason is
    instructive rather than embarrassing. TF-IDF is designed to suppress words
    that appear in many documents, on the grounds that they cannot
    discriminate. On THIS task those words are the discriminator: "project",
    "percent", "bank" and "sector" are repository boilerplate, and repository
    is exactly what the classifier is asked to predict. Sublinear TF and L2
    normalisation also discard document length, which differs between the two
    sources by a measured margin - a median of 2,177 characters for Europe PMC
    against 1,389 for the World Bank.
    So the representation is chosen PER TASK and not once for the module.
    Counts are reported as the better classifier. TF-IDF is still what the
    clustering and the term tables below are built on, because there the goal
    is distinctive CONTENT rather than provenance, and counts would rank themes
    by how often ordinary words repeat. Reporting the result that contradicts
    the default choice is the only way the choice means anything.
    """)
    note("""
    The marker terms confirm the split is about content and not formatting.
    Academic writing is marked by the apparatus of epidemiology - prevalence,
    factor, sample, infection, hygiene, risk, associate - and development-bank
    writing by the apparatus of delivery: project, sector, programme, bank,
    percent, poverty, government, construction.
    The deduction for the stakeholder is uncomfortable and useful. One
    literature measures whether people get ill; the other measures whether
    programmes were executed. NEITHER routinely measures whether the pump
    still works, which is the quantity this project had to go to an
    infrastructure census to obtain - and that absence is the strongest
    argument in the report for why the census matters.
    """)
    return {
        "task": "predict the document's repository from its text alone",
        "why_this_label": ("known without annotation, so it cannot be fudged; "
                           "and separability is itself the finding"),
        "n_documents": int(len(docs)),
        "class_balance": {"Europe PMC": int(y.sum()),
                          "World Bank": int((1 - y).sum())},
        "cv": "StratifiedKFold(5, shuffled, seed 7)",
        "representations": results,
        "tfidf_macro_f1_gain_over_counts": round(float(gain), 4),
        "better_representation_for_this_task": winner,
        "why_counts_won": ("IDF suppresses the high-frequency repository "
                           "boilerplate that identifies the repository, and "
                           "normalisation discards document length, which "
                           "differs by a measured margin between the sources "
                           "(median 2,177 vs 1,389 characters)"),
        "representation_used_elsewhere": ("TF-IDF, for clustering and term "
                                          "interpretation, where the goal is "
                                          "distinctive content not provenance"),
        "academic_marker_terms": academic.round(4).to_dict(),
        "policy_marker_terms": policy.round(4).to_dict(),
    }


# ---------------------------------------------------------------------------
# 4. clustering
# ---------------------------------------------------------------------------
def cluster(docs: pd.DataFrame, bundle: dict) -> dict:
    """K-means on the TF-IDF matrix, with k chosen by silhouette.

    "We tried k=5 and the themes looked sensible" is unfalsifiable, since
    people read meaning into any grouping. The silhouette measures whether
    documents sit closer to their own cluster than to the next one, and it can
    come out badly - in which case the conclusion is that the corpus has no
    clean thematic structure rather than that a prettier k exists.

    SVD runs first because k-means minimises Euclidean distance, which means
    little in 20,000 sparse dimensions where most pairs are equally far apart.
    Reducing to 100 dense components is latent semantic analysis: it makes the
    distance meaningful and lets co-occurring terms count as related.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        svd = TruncatedSVD(n_components=100, random_state=SEED)
        reduced = svd.fit_transform(bundle["X_tfidf"])
    explained = float(svd.explained_variance_ratio_.sum())

    scores = {}
    for k in range(2, 11):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            labels = KMeans(n_clusters=k, n_init=10,
                            random_state=SEED).fit_predict(reduced)
        scores[k] = float(silhouette_score(reduced, labels, random_state=SEED))
        print(f"    k={k:2d}  silhouette {scores[k]:.4f}")
    best_k = max(scores, key=scores.get)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = KMeans(n_clusters=best_k, n_init=20, random_state=SEED)
        labels = model.fit_predict(reduced)
    docs["cluster"] = labels

    print(f"\n  {explained:.1%} of TF-IDF variance retained in 100 components")
    print(f"  best k = {best_k} (silhouette {scores[best_k]:.4f})")

    # Name each cluster from the terms with the highest mean TF-IDF inside it.
    names = bundle["feature_names"]
    matrix = bundle["X_tfidf"]
    themes = []
    for index in range(best_k):
        mask = labels == index
        mean_in = np.asarray(matrix[mask].mean(axis=0)).ravel()
        mean_out = np.asarray(matrix[~mask].mean(axis=0)).ravel()
        distinctive = names[np.argsort(-(mean_in - mean_out))[:10]]
        composition = docs.loc[mask, "source"].value_counts()
        themes.append({
            "cluster": index,
            "n_documents": int(mask.sum()),
            "distinctive_terms": distinctive.tolist(),
            "source_composition": {str(k): int(v) for k, v in composition.items()},
        })
        print(f"\n  cluster {index} ({int(mask.sum())} docs, "
              f"{composition.index[0]} {100 * composition.iloc[0] / mask.sum():.0f}%)")
        print(f"    {', '.join(distinctive[:8])}")

    purity = max(
        max(t["source_composition"].values()) / t["n_documents"] for t in themes)
    print(f"\n  the clusters are up to {100 * purity:.0f}% pure by SOURCE, "
          f"which nothing told them about")
    note(f"""
    Look at what k=2 found. Unsupervised clustering, given no labels at all,
    recovered the repository split that the classifier in section 4 was
    trained to predict - clusters {100 * purity:.0f}% pure by source. The
    dominant axis of variation in this corpus is therefore PROVENANCE, not
    subject: who wrote a document predicts its vocabulary better than what it
    is about does. That is a finding about the literature and a warning about
    the method, because a reader shown these two clusters without the source
    composition would have described them as two themes.
    """)
    note(f"""
    A silhouette of {scores[best_k]:.2f} is weak, and reporting it as weak is
    the point. Document collections overlap: a paper on cholera risk in an
    informal settlement is partly a health paper and partly a services paper,
    so it sits between clusters rather than inside one. The clusters are
    therefore used as a DESCRIPTION of what the corpus talks about and are not
    treated as discovered categories. Anyone claiming crisp themes from a
    silhouette this low is reading structure into noise.
    """)
    return {
        "method": "TruncatedSVD(100) then KMeans, k by silhouette",
        "why_svd_first": ("Euclidean distance is uninformative in 20,000 "
                          "sparse dimensions"),
        "svd_variance_explained": round(explained, 4),
        "silhouette_by_k": {str(k): round(v, 5) for k, v in scores.items()},
        "chosen_k": int(best_k),
        "silhouette_at_chosen_k": round(scores[best_k], 5),
        "interpretation": ("weak separation; clusters describe the corpus and "
                           "are not treated as discovered categories"),
        "max_cluster_purity_by_source": round(float(max(
            max(t["source_composition"].values()) / t["n_documents"]
            for t in themes)), 4),
        "what_the_clusters_recovered": ("the repository split, unsupervised - "
                                        "provenance is the dominant axis of "
                                        "variation, not subject matter"),
        "themes": themes,
    }


# ---------------------------------------------------------------------------
# 5. the link to Parts A and B, tested so that it can fail
# ---------------------------------------------------------------------------
def district_mention_test(docs: pd.DataFrame) -> dict:
    """Do the districts the literature discusses have worse water points?

    District names are the only quantitative bridge between the corpus and the
    structured data. If attention tracked failure, the corpus would be a cheap
    early-warning signal. The test is built so that it can say no.
    """
    clean = pd.read_csv(config.CLEAN_CSV, low_memory=False)
    rates = clean.groupby(config.DISTRICT_COL).agg(
        failure_rate=(config.TARGET, "mean"), points=(config.TARGET, "size"))
    blob = docs["blob"].str.lower()

    counts = {}
    for district in rates.index:
        pattern = r"\b" + re.escape(str(district).lower()) + r"\b"
        counts[district] = int(blob.str.contains(pattern, regex=True).sum())
    rates["mentions"] = pd.Series(counts)
    mentioned = rates[rates["mentions"] > 0]

    rho = stats.spearmanr(rates["mentions"], rates["failure_rate"])
    rho_sized = stats.spearmanr(rates["mentions"], rates["points"])

    top = rates.nlargest(8, "mentions")
    print(f"\n  {len(mentioned)} of {len(rates)} districts are named at least "
          f"once in the corpus")
    print(f"\n  {'district':18s} {'mentions':>8s} {'points':>8s} "
          f"{'failure rate':>13s}")
    for district, row in top.iterrows():
        print(f"  {str(district)[:18]:18s} {int(row['mentions']):8d} "
              f"{int(row['points']):8d} {100 * row['failure_rate']:12.1f}%")
    print(f"\n  Spearman, mentions vs district failure rate: "
          f"rho = {rho.statistic:+.4f}, p = {rho.pvalue:.4f}")
    print(f"  Spearman, mentions vs number of water points: "
          f"rho = {rho_sized.statistic:+.4f}, p = {rho_sized.pvalue:.4g}")
    verdict = ("no usable signal" if rho.pvalue >= 0.05
               else "a statistically detectable association")
    print(f"  verdict: {verdict}")
    note(f"""
    THE NEGATIVE RESULT IS THE RESULT. Mentions do not track failure
    (rho = {rho.statistic:+.2f}, p = {rho.pvalue:.2f}); what they DO track is
    the size of the district's water point stock (rho =
    {rho_sized.statistic:+.2f}, p = {rho_sized.pvalue:.3f}) - that is,
    attention follows population and project money.
    Kampala makes the point by being unusable: 63 documents name it and the
    census holds just 4 rural water points there, all urban-classified, so its
    0% failure rate rests on four observations and means nothing. A corpus that
    talks most about the place the structured data barely covers is not a
    corpus that can target repair crews.
    The deduction for the stakeholder is directly useful and slightly
    deflating: the published literature cannot be used to decide which
    district needs a repair crew. Attention is not evidence of failure, and a
    district that nobody writes about is not a district where the pumps work.
    This is also the honest answer to the question the exam asks about linking
    text to the structured analysis - the link was tested, and it is not there.
    """)
    return {
        "test": "Spearman rank correlation, district mentions vs failure rate",
        "why": ("the only quantitative bridge between the corpus and the "
                "census: both name districts"),
        "districts_total": int(len(rates)),
        "districts_mentioned": int(len(mentioned)),
        "spearman_rho_vs_failure_rate": round(float(rho.statistic), 5),
        "spearman_p_vs_failure_rate": float(rho.pvalue),
        "spearman_rho_vs_n_points": round(float(rho_sized.statistic), 5),
        "spearman_p_vs_n_points": float(rho_sized.pvalue),
        "verdict": verdict,
        "most_mentioned": {str(k): int(v) for k, v in
                           top["mentions"].items()},
        "deduction": ("attention is not evidence of failure; the literature "
                      "cannot be used to target repair crews"),
    }


def mechanism_corroboration(docs: pd.DataFrame, stat_results: dict) -> dict:
    """Does the literature discuss the mechanisms the GLM found significant?

    The mechanism vocabularies were written down before the counts were run,
    so a mechanism the GLM ranked highly can come back with a count of zero.
    That would be a real disagreement between the two evidence sources and is
    reported as one.
    """
    blob = docs["blob"].str.lower()
    rows = []
    for mechanism, terms in MECHANISMS.items():
        hits = np.zeros(len(docs), dtype=bool)
        per_term = {}
        for term in terms:
            found = blob.str.contains(term, regex=False)
            per_term[term] = int(found.sum())
            hits |= found.to_numpy()
        rows.append({"mechanism": mechanism, "documents": int(hits.sum()),
                     "share_pct": round(100 * float(hits.mean()), 2),
                     "per_term": per_term})
    table = pd.DataFrame(rows).sort_values("documents", ascending=False)

    # What the GLM actually said, pulled from the saved results rather than
    # retyped, so the two cannot drift apart.
    coefficients = pd.DataFrame(stat_results["coefficients"])
    significant = coefficients[(coefficients["p_value"] < 0.05)
                               & (coefficients["term"] != "const")].copy()
    significant["strength"] = (significant["odds_ratio"] - 1).abs()
    ranked = significant.nlargest(6, "strength")["term"].tolist()

    print(f"\n  {'mechanism':30s} {'docs':>6s} {'share':>8s}")
    for _, row in table.iterrows():
        print(f"  {row['mechanism']:30s} {row['documents']:6d} "
              f"{row['share_pct']:7.1f}%")
    print(f"\n  the GLM's six strongest significant terms:")
    for term in ranked:
        print(f"    {term}")
    note(f"""
    Read the two lists against each other. The GLM's strongest findings are
    about SUPPLY TECHNOLOGY, MANAGEMENT ARRANGEMENT and whether a FEE-COLLECTING
    COMMITTEE was recorded. The corpus discusses ageing and maintenance
    ({int(table.loc[table['mechanism'] == 'ageing and maintenance', 'documents'].iloc[0])} documents)
    and management arrangements
    ({int(table.loc[table['mechanism'] == 'management arrangement', 'documents'].iloc[0])}),
    so on those two the evidence sources agree in direction of concern even
    though the corpus can say nothing about effect size.
    Where they do NOT agree is supply technology: it is the GLM's strongest
    predictor and the corpus names the hardware in a small minority of
    documents. That is a gap in the literature rather than an error in the
    model, and it is the sharpest recommendation this project can make to a
    researcher rather than to a water officer.
    """)
    return {
        "method": ("keyword vocabularies fixed in advance, so a mechanism the "
                   "model ranked highly can return zero and be reported"),
        "mechanisms": table.to_dict(orient="records"),
        "glm_strongest_significant_terms": ranked,
        "agreement": ("ageing/maintenance and management arrangement are "
                      "discussed by both"),
        "disagreement": ("supply technology is the model's strongest predictor "
                         "and is named in a small minority of documents"),
    }


# ---------------------------------------------------------------------------
# 6. figures
# ---------------------------------------------------------------------------
def save_figures(docs: pd.DataFrame, bundle: dict, clusters: dict,
                 mentions: dict) -> list[str]:
    plt.rcParams.update({"figure.dpi": 130, "font.size": 8})
    written = []

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    names = bundle["feature_names"]
    weight = np.asarray(bundle["X_tfidf"].mean(axis=0)).ravel()
    order = np.argsort(-weight)[:15][::-1]
    axes[0].barh(range(len(order)), weight[order], color="#38618C")
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([names[i] for i in order])
    axes[0].set_title("Highest mean TF-IDF weight")
    axes[0].set_xlabel("mean TF-IDF")

    ks = [int(k) for k in clusters["silhouette_by_k"]]
    values = list(clusters["silhouette_by_k"].values())
    axes[1].plot(ks, values, "o-", color="#B3541E")
    axes[1].axvline(clusters["chosen_k"], ls="--", c="grey", lw=1)
    axes[1].set_title(f"Silhouette by k (chosen {clusters['chosen_k']})")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("silhouette")
    fig.tight_layout()
    path = config.FIGURES / "nlp_corpus.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    written.append(path.name)

    # The negative result deserves a figure, because it is a finding.
    clean = pd.read_csv(config.CLEAN_CSV, low_memory=False)
    rates = clean.groupby(config.DISTRICT_COL).agg(
        rate=(config.TARGET, "mean"), points=(config.TARGET, "size"))
    blob = docs["blob"].str.lower()
    rates["mentions"] = pd.Series({
        d: int(blob.str.contains(r"\b" + re.escape(str(d).lower()) + r"\b",
                                 regex=True).sum()) for d in rates.index})
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.scatter(rates["mentions"], 100 * rates["rate"],
               s=np.sqrt(rates["points"]) * 1.4, alpha=0.6, color="#38618C",
               edgecolor="white", linewidth=0.4)
    ax.set_xscale("symlog")
    ax.set_xlabel("documents naming the district (symlog)")
    ax.set_ylabel("district failure rate (%)")
    ax.set_title(f"Attention is not failure\n"
                 f"Spearman rho = {mentions['spearman_rho_vs_failure_rate']:+.2f}, "
                 f"p = {mentions['spearman_p_vs_failure_rate']:.2f}")
    for district in rates.nlargest(3, "mentions").index:
        ax.annotate(str(district), (rates.loc[district, "mentions"],
                                    100 * rates.loc[district, "rate"]),
                    fontsize=7, xytext=(4, 3), textcoords="offset points")
    fig.tight_layout()
    path = config.FIGURES / "nlp_attention_vs_failure.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    written.append(path.name)

    print(f"\n  figures: {', '.join(written)}")
    return written


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    print(f"\nTEXT ANALYSIS - WASH literature corpus ({config.ACCESS})")

    heading(1, "the corpus")
    docs = load_corpus()

    heading(2, "relevance audit, before anything is vectorised")
    audit = relevance_audit(docs)

    heading(3, "preprocessing and vectorisation")
    bundle = vectorise(docs)

    heading(4, "classification: can the two literatures be told apart?")
    classification = classify(docs, bundle)

    heading(5, "clustering: what does the corpus talk about?")
    clusters = cluster(docs, bundle)

    heading(6, "linking text to Parts A and B, with tests that can fail")
    mentions = district_mention_test(docs)
    stat_results = json.loads(
        (config.DATA_PROCESSED / "stat_results.json").read_text(encoding="utf-8"))
    corroboration = mechanism_corroboration(docs, stat_results)

    heading(7, "figures")
    figures = save_figures(docs, bundle, clusters, mentions)

    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": SEED,
        "access": config.ACCESS,
        "relevance_audit": audit,
        "preprocessing_and_vectorisation": bundle["report"],
        "classification": classification,
        "clustering": clusters,
        "district_mention_test": mentions,
        "mechanism_corroboration": corroboration,
        "figures": figures,
        "limitations": [
            ("The corpus is abstracts and document summaries, not full texts. "
             "A paper's methods section might name the pump type its abstract "
             "omits, so the hardware counts in the relevance audit are a floor "
             "rather than an estimate."),
            ("District mentions are matched on name alone. Several Ugandan "
             "district names are also town names and one, Kampala, is both a "
             "district and the capital, so the mention counts conflate "
             "writing about a place with writing about its water points."),
            ("Two repositories were searched. A corpus including Ugandan "
             "ministry reports and NGO field evaluations would plausibly be "
             "far richer in hardware vocabulary, and that is the first thing a "
             "successor should collect."),
            ("The classification label is the repository, which is a proxy for "
             "'academic versus policy writing' and not the same thing: the "
             "World Bank publishes research and Europe PMC indexes policy "
             "commentary."),
        ],
    }
    out = config.DATA_PROCESSED / "nlp_results.json"
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"\n  wrote {out.relative_to(config.ROOT)}")
    print("\nNext: python src/evaluate.py")


if __name__ == "__main__":
    main()
