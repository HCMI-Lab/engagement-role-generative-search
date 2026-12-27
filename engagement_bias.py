import logging
import os
from datetime import datetime

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import yaml
from patsy import dmatrix
from scipy import stats as ss
from statsmodels.duration.hazard_regression import PHReg


def load_config() -> dict:
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def setup_logging(config: dict, name: str) -> logging.Logger:
    log_dir = config["project"]["log_dir"]
    os.makedirs(log_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(log_dir, f"{name}_{stamp}.log")),
            logging.StreamHandler(),
        ],
        force=True,
    )
    return logging.getLogger(name)


def within_query_z(df, col):
    g = df.groupby("query_id")[col]
    z = (df[col] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    return z.fillna(0.0)


def load(csv_path, shown_conds, k_display, liwc_features, logger):
    logger.info(f"Reading: {csv_path}")
    df = pd.read_csv(
        csv_path, dtype={"query_id": str, "query_key": str, "source_id": str}
    )
    df["model"] = df["answer_model"]
    df["cond"] = df["condition"].str[:2]
    for c in ["position", "likes", "relevance_score", "cited"] + liwc_features:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["cited"] = (df["cited"].fillna(0) > 0).astype(int)

    df["likes_shown"] = df["cond"].isin(shown_conds)
    df["log_likes"] = np.log1p(df["likes"])
    df["log_likes_wz"] = within_query_z(df, "log_likes")
    df["rel_score_z"] = within_query_z(df, "relevance_score")

    df["norm_position"] = (df["position"] - 1) / (k_display - 1)
    m, s = df["norm_position"].mean(), df["norm_position"].std(ddof=0)
    df["norm_position_z"] = (df["norm_position"] - m) / (s or 1.0)

    liwc = [f for f in liwc_features if f in df.columns]
    for f in liwc:
        s = df[f].std(ddof=0)
        df[f"{f}_z"] = (df[f] - df[f].mean()) / (s or 1.0)

    df["likes_shown_slope"] = df["log_likes_wz"] * df["likes_shown"].astype(int)
    df["qdm"] = (
        df["query_id"].astype(str)
        + "__"
        + df["source_id"].astype(str)
        + "__"
        + df["model"].astype(str)
    )

    logger.info(
        f"{len(df)} rows | {df['query_id'].nunique()} queries | "
        f"{df['qdm'].nunique()} (query, post, model) strata"
    )
    return df, liwc


def bh_fdr(pvalues):
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def tidy(res, label):
    ci = np.asarray(res.conf_int())
    out = pd.DataFrame(
        {
            "model": label,
            "term": list(res.params.index),
            "estimate": res.params.values,
            "std_err": res.bse.values,
            "z": res.tvalues.values,
            "p_value": res.pvalues.values,
            "ci_low": ci[:, 0],
            "ci_high": ci[:, 1],
        }
    )
    out["odds_ratio"] = np.exp(out["estimate"])
    out["or_low"] = np.exp(out["ci_low"])
    out["or_high"] = np.exp(out["ci_high"])
    return out


def fit_phreg(d, rhs, group_col):
    X = dmatrix(rhs + " - 1", data=d, return_type="dataframe")
    time = np.where(d["cited"].values == 1, 1.0, 2.0)
    strata = pd.factorize(d[group_col])[0]
    res = PHReg(
        time,
        X.values,
        status=d["cited"].astype(int).values,
        strata=strata,
        ties="efron",
    ).fit()
    return (
        pd.Series(np.asarray(res.params), index=list(X.columns)),
        pd.Series(np.asarray(res.bse), index=list(X.columns)),
    )


def fit_conditional_logit(df, rhs, label, logger):
    d = df.dropna(subset=["cited"]).copy()
    d["cited"] = d["cited"].astype(int)
    params, bse = fit_phreg(d, rhs, "qdm")
    z = params.values / bse.values
    lo = params.values - 1.959964 * bse.values
    hi = params.values + 1.959964 * bse.values

    nun = d.groupby("qdm")["cited"].transform("nunique").values
    n_inf = int(pd.Series(nun > 1).groupby(pd.factorize(d["qdm"])[0]).first().sum())
    logger.info(
        f"{label}: rows={len(d)}, strata={d['qdm'].nunique()}, "
        f"informative_strata={n_inf}"
    )

    out = pd.DataFrame(
        {
            "model": label,
            "term": list(params.index),
            "estimate": params.values,
            "std_err": bse.values,
            "z": z,
            "p_value": 2 * ss.norm.sf(np.abs(z)),
            "ci_low": lo,
            "ci_high": hi,
        }
    )
    out["odds_ratio"] = np.exp(out["estimate"])
    out["or_low"] = np.exp(out["ci_low"])
    out["or_high"] = np.exp(out["ci_high"])
    return out


def cluster_bootstrap(df, rhs, label, n_boot, seed, logger):
    rng = np.random.default_rng(seed)
    clusters = df["query_id"].unique()
    by = {c: g for c, g in df.groupby("query_id")}
    draws, ok = [], 0
    for _ in range(n_boot):
        parts = []
        for i, c in enumerate(rng.choice(clusters, size=len(clusters), replace=True)):
            g = by[c].copy()
            g["qdm"] = g["qdm"].astype(str) + f"|b{i}"
            parts.append(g)
        try:
            params, _ = fit_phreg(pd.concat(parts, ignore_index=True), rhs, "qdm")
            draws.append(float(params["likes_shown_slope"]))
            ok += 1
        except Exception:
            continue
    logger.info(f"{label}: cluster bootstrap {ok}/{n_boot} converged")
    arr = np.asarray(draws, dtype=float)
    if arr.size == 0:
        return pd.DataFrame()
    return pd.DataFrame(
        [
            {
                "model": label,
                "term": "likes_shown_slope",
                "n_boot_ok": arr.size,
                "boot_se": arr.std(ddof=1),
                "boot_or": float(np.exp(np.median(arr))),
                "boot_or_low": float(np.exp(np.percentile(arr, 2.5))),
                "boot_or_high": float(np.exp(np.percentile(arr, 97.5))),
            }
        ]
    )


def main():
    config = load_config()
    logger = setup_logging(config, "engagement_bias")

    ecfg = config["engagement"]
    out_root = config["project"]["out_dir"]
    out_dir = os.path.join(out_root, ecfg["out_subdir"])
    csv_path = os.path.join(out_root, ecfg["input"])
    os.makedirs(out_dir, exist_ok=True)

    ref_m = ecfg["reference_model"]
    n_boot = ecfg["fe_bootstrap"]
    seed = ecfg["fe_bootstrap_seed"]

    df, liwc = load(
        csv_path,
        config["design"]["shown_conditions"],
        config["design"]["k_display"],
        config["design"]["liwc_features"],
        logger,
    )

    f1 = (
        "cited ~ norm_position_z + rel_score_z + log_likes_wz:C(cond) + C(cond) "
        f"+ C(model, Treatment('{ref_m}')) + C(domain)"
    )
    if liwc:
        f1 += " + " + " + ".join(f"{f}_z" for f in liwc)
    need = ["norm_position_z", "rel_score_z", "log_likes_wz"] + [f"{f}_z" for f in liwc]
    s1 = df.dropna(subset=need)
    res1 = smf.gee(
        f1,
        groups="query_id",
        data=s1.sort_values("query_id"),
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit(maxiter=200)
    t1 = tidy(res1, "M1_gee")
    t1["q_value"] = np.nan
    if liwc:
        mask = t1["term"].isin([f"{f}_z" for f in liwc])
        t1.loc[mask, "q_value"] = bh_fdr(t1.loc[mask, "p_value"].values)
    logger.info(f"M1_gee fitted (n={len(s1)})")

    m2_rhs = "norm_position_z + likes_shown_slope"
    m3_rhs = "likes_shown_slope"
    d3 = df[df["cond"].isin(["C1", "C3"])].copy()
    tables = [
        t1,
        fit_conditional_logit(df, m2_rhs, "M2_postFE", logger),
        fit_conditional_logit(d3, m3_rhs, "M3_C1vsC3", logger),
    ]

    if n_boot > 0:
        boot = [
            cluster_bootstrap(df, m2_rhs, "M2_postFE", n_boot, seed, logger),
            cluster_bootstrap(d3, m3_rhs, "M3_C1vsC3", n_boot, seed, logger),
        ]
        boot = [b for b in boot if not b.empty]
        if boot:
            bt = pd.concat(boot, ignore_index=True)
            bt.round(5).to_csv(os.path.join(out_dir, "fe_bootstrap.csv"), index=False)
            logger.info("\n=== FE bootstrap ===\n" + bt.round(4).to_string(index=False))

    coefs = pd.concat(tables, ignore_index=True)
    coefs.round(5).to_csv(os.path.join(out_dir, "coefficients.csv"), index=False)

    likes = coefs[
        coefs["term"].str.contains(r"log_likes_wz|likes_shown_slope", regex=True)
    ]
    likes.round(5).to_csv(os.path.join(out_dir, "likes_effects.csv"), index=False)
    logger.info(
        "\n=== Like effects (OR per within-query SD) ===\n"
        + likes[["model", "term", "odds_ratio", "or_low", "or_high", "p_value"]]
        .round(4)
        .to_string(index=False)
    )
    logger.info(f"\nWrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
