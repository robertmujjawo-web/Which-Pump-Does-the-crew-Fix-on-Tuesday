"""The binomial GLM, in its own module so that it pickles.

A class defined in a directly-run script pickles as `__main__.ClassName` and
then loads only in a process whose `__main__` defines the same class - so in
the training script and nowhere else, including the Streamlit app. Defined
here, its pickled path is `stat_model.LogisticGLMModel`, which resolves
anywhere src/ is importable.

The design matrix is built by hand rather than through statsmodels' formula
interface, whose fitted result carries a patsy DesignInfo that does not
survive a pickle round-trip reliably. Building from an explicit specification
- training categorical levels, numeric columns, interaction pairs - means the
model stores plain data: column names and coefficients. It also forces a
decision a formula hides, namely what to do with an unseen category. Here it
lands in the reference level and predict() reports how often that happened.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm


def _link(name: str):
    """The link object, under whichever name this statsmodels version uses."""
    links = sm.families.links
    for attribute in (name.capitalize(), name.lower(), name.upper()):
        candidate = getattr(links, attribute, None)
        if candidate is not None:
            return candidate() if isinstance(candidate, type) else candidate
    raise ValueError(f"unknown link {name!r}")


@dataclass
class DesignSpec:
    """Everything needed to rebuild the training design matrix at predict time."""

    numeric: list[str] = field(default_factory=list)
    categorical: dict[str, list[str]] = field(default_factory=dict)
    # Interaction pairs as (categorical column, numeric column).
    interactions: list[tuple[str, str]] = field(default_factory=list)
    reference: dict[str, str] = field(default_factory=dict)
    # Training median of each numeric column, used to impute at predict
    # time. Stored rather than recomputed, so a single-row prediction in the
    # app is imputed with the training median and not with itself.
    numeric_median: dict[str, float] = field(default_factory=dict)
    # Numeric columns entering an interaction are centred on their training
    # mean. With management x age, the management coefficient is otherwise the
    # effect at age 0 - a point installed this year - which is not a useful
    # quantity and is not comparable between specifications measuring age from
    # different reference dates. Centring makes it the effect at mean age. It
    # is a linear reparameterisation: fitted probabilities are unchanged.
    center: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, numeric: list[str],
                   categorical: list[str],
                   interactions: list[tuple[str, str]] | None = None,
                   min_level_rows: int = 200) -> "DesignSpec":
        spec = cls(numeric=list(numeric), interactions=list(interactions or []))
        for column in categorical:
            counts = frame[column].astype(str).value_counts()
            # Levels below the floor are pooled into the reference category.
            # Three observations give a standard error wide enough to be
            # meaningless, and in a logit they can separate perfectly and send
            # the coefficient to infinity.
            keep = counts[counts >= min_level_rows].index.tolist()
            if not keep:
                keep = counts.index[:1].tolist()
            # The reference level is the most common one, so every reported
            # odds ratio is "relative to the typical water point".
            spec.reference[column] = keep[0]
            spec.categorical[column] = keep
        interacting = {numeric_column for _, numeric_column in spec.interactions}
        for column in numeric:
            values = pd.to_numeric(frame[column], errors="coerce")
            spec.numeric_median[column] = float(values.median())
            if column in interacting:
                spec.center[column] = float(values.mean())
        return spec

    def build(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Return the design matrix and a report of what had to be coerced."""
        out = pd.DataFrame(index=frame.index)
        report = {"unseen_levels": {}, "imputed_numeric": {}}

        for column in self.numeric:
            values = pd.to_numeric(frame.get(column), errors="coerce")
            missing = int(values.isna().sum())
            if missing:
                report["imputed_numeric"][column] = missing
            # Impute with the training median, then centre on the training
            # mean. Both constants come from the spec, never from the batch
            # being scored.
            out[column] = (values.fillna(self.numeric_median.get(column, 0.0))
                           - self.center.get(column, 0.0))

        for column, levels in self.categorical.items():
            raw = frame.get(column)
            series = (pd.Series("", index=frame.index) if raw is None
                      else raw.astype(str))
            unseen = int((~series.isin(levels)).sum())
            if unseen:
                report["unseen_levels"][column] = unseen
            reference = self.reference[column]
            for level in levels:
                if level == reference:
                    continue          # reference level is the intercept
                out[f"{column}[{level}]"] = (series == level).astype(float)

        for column, numeric_column in self.interactions:
            levels = self.categorical.get(column, [])
            reference = self.reference.get(column)
            for level in levels:
                if level == reference:
                    continue
                dummy = out.get(f"{column}[{level}]")
                if dummy is None:
                    continue
                out[f"{column}[{level}]:{numeric_column}"] = (
                    dummy * out[numeric_column])

        return out, report


class LogisticGLMModel:
    """Binomial GLM with a logit link and cluster-robust inference.

    The link is chosen for four reasons, tested against the alternatives in
    train_stat.py: the outcome is binary; fitted values must stay inside
    (0, 1), which a linear probability model does not guarantee and which
    matters because the officer ranks on them; exp(coefficient) is an odds
    ratio, the only effect measure comparable across districts with different
    base rates; and np(1-p) is the mean-variance relationship a binary outcome
    has rather than one imposed on it.
    """

    def __init__(self, spec: DesignSpec, cluster_column: str | None = None,
                 link: str = "logit"):
        self.spec = spec
        self.cluster_column = cluster_column
        self.link = link
        self.columns: list[str] = []
        self.params: np.ndarray | None = None
        self.bse_naive: np.ndarray | None = None
        self.bse_robust: np.ndarray | None = None
        self.pvalues_robust: np.ndarray | None = None
        self.conf_int_robust: np.ndarray | None = None
        # The full robust covariance, not only its diagonal. A joint test of
        # several coefficients needs the off-diagonal terms; summing squared
        # z-statistics treats the estimates as independent, which makes the
        # test anti-conservative when they are correlated.
        self.cov_robust: np.ndarray | None = None
        self.llf: float | None = None
        self.aic: float | None = None
        self.deviance: float | None = None
        self.df_resid: int | None = None
        self.n_obs: int | None = None
        self.n_clusters: int | None = None
        self.converged: bool | None = None

    # -- fitting -----------------------------------------------------------
    def fit(self, frame: pd.DataFrame, target: str) -> "LogisticGLMModel":
        design, _ = self.spec.build(frame)
        design = sm.add_constant(design, has_constant="add")
        self.columns = design.columns.tolist()
        y = frame[target].astype(float).to_numpy()

        model = sm.GLM(y, design.to_numpy(),
                       family=sm.families.Binomial(link=_link(self.link)))
        naive = model.fit()

        if self.cluster_column and self.cluster_column in frame.columns:
            codes = pd.factorize(frame[self.cluster_column])[0]
            robust = model.fit(cov_type="cluster",
                               cov_kwds={"groups": codes, "use_correction": True})
            self.n_clusters = int(len(np.unique(codes)))
        else:
            robust = naive
            self.n_clusters = None

        self.params = np.asarray(robust.params, dtype=float)
        self.bse_naive = np.asarray(naive.bse, dtype=float)
        self.bse_robust = np.asarray(robust.bse, dtype=float)
        self.pvalues_robust = np.asarray(robust.pvalues, dtype=float)
        self.conf_int_robust = np.asarray(robust.conf_int(), dtype=float)
        self.cov_robust = np.asarray(robust.cov_params(), dtype=float)
        self.llf = float(naive.llf)
        self.aic = float(naive.aic)
        self.deviance = float(naive.deviance)
        self.df_resid = int(naive.df_resid)
        self.n_obs = int(len(y))
        self.converged = bool(naive.converged)
        return self

    # -- prediction --------------------------------------------------------
    def joint_wald(self, terms: list[int]) -> float:
        """Joint Wald p-value for a block of coefficients, cluster-robust.

        beta' V^-1 beta on the block, with V the robust covariance restricted
        to it. Three marginal tests at 0.05 are not a 5% test of the block.
        """
        if not terms or self.cov_robust is None:
            return float("nan")
        beta = self.params[terms]
        block = self.cov_robust[np.ix_(terms, terms)]
        try:
            statistic = float(beta @ np.linalg.solve(block, beta))
        except np.linalg.LinAlgError:
            statistic = float(beta @ np.linalg.pinv(block) @ beta)
        from scipy import stats as _stats
        return float(_stats.chi2.sf(statistic, len(terms)))

    def predict_proba(self, frame: pd.DataFrame,
                      report: bool = False) -> np.ndarray | tuple:
        if self.params is None:
            raise RuntimeError("the model is not fitted")
        design, build_report = self.spec.build(frame)
        design = sm.add_constant(design, has_constant="add")
        # Reindex to the training columns: a category absent from this batch
        # still occupies its column, and a column that did not exist in
        # training is dropped.
        design = design.reindex(columns=self.columns, fill_value=0.0)
        linear = design.to_numpy() @ self.params
        probability = _link(self.link).inverse(linear)
        return (probability, build_report) if report else probability

    # -- inference ---------------------------------------------------------
    @property
    def effect_measure(self) -> str:
        """What exp(coefficient) means under this link - it is not always an OR."""
        return ("odds ratio" if self.link == "logit" else
                f"exp({self.link} coefficient), NOT an odds ratio")

    def summary_frame(self) -> pd.DataFrame:
        """Coefficients as odds ratios, with cluster-robust inference.

        The odds_ratio column is an odds ratio only under the logit link.
        Under probit it is exp of a latent-scale coefficient, which is why
        effect_measure exists and why the sensitivity table reports the probit
        row's direction and significance but not its magnitude.
        """
        table = pd.DataFrame({
            "term": self.columns,
            "coefficient": self.params,
            "odds_ratio": np.exp(self.params),
            "se_naive": self.bse_naive,
            "se_cluster_robust": self.bse_robust,
            "p_value": self.pvalues_robust,
            "or_ci_low": np.exp(self.conf_int_robust[:, 0]),
            "or_ci_high": np.exp(self.conf_int_robust[:, 1]),
        })
        table["se_inflation"] = table["se_cluster_robust"] / table["se_naive"]
        return table

    @property
    def se_inflation_ratio(self) -> float:
        """Median ratio of cluster-robust to naive standard errors.

        How much narrower the intervals would have been had the 77,048 points
        been treated as independent.
        """
        return float(np.median(self.bse_robust / self.bse_naive))
