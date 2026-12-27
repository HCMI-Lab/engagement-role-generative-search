import logging
import os
from datetime import datetime

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import yaml

CONTRASTS = {"C1_vs_C2": "C2", "C1_vs_C3": "C3", "C1_vs_C4": "C4"}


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


def kappa(K, na, nb, k, min_pool):
    if K < min_pool:
        return np.nan
    pa, pb = na / K, nb / K
    p_e = pa * pb + (1 - pa) * (1 - pb)
    if 1 - p_e < 1e-12:
        return np.nan
    p_o = (2 * k + K - na - nb) / K
    return (p_o - p_e) / (1 - p_e)


def load(csv_path, pool, logger):
    logger.info(f"Reading: {csv_path} (pool={pool})")
    df = pd.read_csv(
        csv_path, dtype={"query_id": str, "query_key": str, "source_id": str}
    )
    df["model"] = df["answer_model"]
    df["cond"] = df["condition"].str[:2]
    df["cited"] = (pd.to_numeric(df["cited"], errors="coerce").fillna(0) > 0).astype(
        int
    )

    if pool == "full":
        n0 = len(df)
        df = df[df["answer_keep"].astype(bool)]
        logger.info(f"dropped {n0 - len(df)} rows from runs failing answer_keep")

    pools = df.groupby(["query_id", "model", "cond"], observed=True)["source_id"].agg(
        frozenset
    )
    if (pools.groupby(["query_id", "model"]).nunique() > 1).any():
        raise ValueError("blocks with differing pools across conditions")

    k = df.groupby(["query_id", "model", "cond"], observed=True)["source_id"].nunique()
    logger.info(
        f"{len(df)} rows | {df['query_id'].nunique()} queries | "
        f"pool size median {k.median():.0f}, min {k.min()}, max {k.max()}"
    )
    return df


def build_pairs(df, min_pool):
    keys = ["domain", "model", "query_id", "cond"]
    cells = (
        df.groupby(keys, observed=True)
        .agg(n_pool=("source_id", "nunique"))
        .reset_index()
    )
    cited = (
        df[df["cited"] == 1]
        .groupby(keys, observed=True)["source_id"]
        .agg(frozenset)
        .reset_index(name="s")
    )
    cells = cells.merge(cited, how="left", on=keys)
    cells["s"] = cells["s"].map(
        lambda v: v if isinstance(v, frozenset) else frozenset()
    )

    wide = cells.pivot(
        index=["domain", "model", "query_id"], columns="cond", values=["s", "n_pool"]
    )
    rows = []
    for (dom, mdl, q), r in wide.iterrows():
        a = r[("s", "C1")]
        if not isinstance(a, frozenset) or pd.isna(r[("n_pool", "C1")]):
            continue
        K = int(r[("n_pool", "C1")])
        for name, cond in CONTRASTS.items():
            b = r[("s", cond)]
            if not isinstance(b, frozenset):
                continue
            rows.append(
                {
                    "domain": dom,
                    "model": mdl,
                    "query_id": q,
                    "contrast": name,
                    "n_pool": K,
                    "n_c1": len(a),
                    "n_alt": len(b),
                    "kappa": kappa(K, len(a), len(b), len(a & b), min_pool),
                    "dropped": (len(a) - len(a & b)) / len(a) if a else np.nan,
                }
            )
    return pd.DataFrame(rows)


def complete_blocks(p):
    p = p[p["kappa"].notna()]
    n = p.groupby(["query_id", "model"], observed=True)["contrast"].nunique()
    keep = set(n[n == len(CONTRASTS)].index)
    return p[[(q, m) in keep for q, m in zip(p["query_id"], p["model"])]]


def wald_contrast(p):
    covars = [c for c in ("model", "domain") if p[c].nunique() > 1]
    formula = "kappa ~ C(contrast)" + "".join(f" + C({c})" for c in covars)
    res = smf.gee(
        formula,
        groups="query_id",
        data=p.sort_values("query_id"),
        family=sm.families.Gaussian(),
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit(maxiter=200)
    names = list(res.params.index)
    idx = [i for i, n in enumerate(names) if "C(contrast)" in n]
    L = np.zeros((len(idx), len(names)))
    for r, i in enumerate(idx):
        L[r, i] = 1.0
    w = res.wald_test(L, scalar=True)
    return float(np.ravel(w.statistic)[0]), len(idx), float(np.ravel(w.pvalue)[0])


def fit(p, label):
    chi2, df, pv = wald_contrast(p)
    m = p["kappa"].mean()
    per_q = p.groupby("query_id")["kappa"].mean()
    se = per_q.std(ddof=1) / np.sqrt(len(per_q))
    return {
        "sample": label,
        "n_pairs": len(p),
        "n_queries": p["query_id"].nunique(),
        "kappa_mean": m,
        "ci_lo": m - 1.96 * se,
        "ci_hi": m + 1.96 * se,
        "dropped_mean": p["dropped"].mean(),
        "wald_chi2": chi2,
        "df": df,
        "p_value": pv,
    }


def consistency(p, logger):
    rows = []
    for level in ("model", "domain"):
        for v, g in p.groupby(level, observed=True):
            chi2, df, pv = wald_contrast(g)
            km = g.groupby("contrast")["kappa"].mean()
            rows.append(
                {
                    "level": level,
                    "value": v,
                    "n": len(g),
                    "kappa_mean": g["kappa"].mean(),
                    "wald_chi2": chi2,
                    "df": df,
                    "p_value": pv,
                    "c3_closest": km.idxmax() == "C1_vs_C3",
                }
            )
    t = pd.DataFrame(rows)
    cells = p.groupby(["domain", "model", "contrast"])["kappa"].mean().unstack()
    same = (cells["C1_vs_C3"] > cells["C1_vs_C2"]) & (
        cells["C1_vs_C3"] > cells["C1_vs_C4"]
    )
    logger.info(
        f"\ncontrast effect at p<.001 in "
        f"{int(((t.level == 'model') & (t.p_value < .001)).sum())}/"
        f"{int((t.level == 'model').sum())} models and "
        f"{int(((t.level == 'domain') & (t.p_value < .001)).sum())}/"
        f"{int((t.level == 'domain').sum())} domains; C3 closest to baseline in "
        f"{int(same.sum())}/{len(cells)} cells"
    )
    logger.info("\n=== Consistency ===\n" + t.round(4).to_string(index=False))
    return t


def kappa_grid(p):
    rows = []
    for level, key in (("pooled", None), ("model", "model"), ("domain", "domain")):
        groups = [("Pooled", p)] if key is None else list(p.groupby(key, observed=True))
        for v, g in groups:
            means = g.groupby("contrast", observed=True)["kappa"].mean()
            row = {"level": level, "stratum": str(v), "n": len(g)}
            row.update({c: means.get(c, np.nan) for c in CONTRASTS})
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    config = load_config()
    logger = setup_logging(config, "composition")

    ccfg = config["composition"]
    out_root = config["project"]["out_dir"]
    pool = ccfg["pool"]
    min_pool = ccfg["min_pool"]
    csv_path = os.path.join(out_root, ccfg["input_full" if pool == "full" else "input"])
    out_dir = os.path.join(
        out_root, ccfg["out_subdir_full" if pool == "full" else "out_subdir"]
    )
    os.makedirs(out_dir, exist_ok=True)

    df = load(csv_path, pool, logger)
    pairs = build_pairs(df, min_pool)
    pairs.round(5).to_csv(os.path.join(out_dir, "pairs.csv"), index=False)
    logger.info(
        f"{len(pairs)} pairs built, {int(pairs['kappa'].isna().sum())} with kappa "
        f"undefined"
    )

    blocks = complete_blocks(pairs)
    results = pd.DataFrame(
        [
            fit(blocks, "complete blocks"),
            fit(pairs[pairs["kappa"].notna()], "all estimable pairs"),
        ]
    )
    results.round(5).to_csv(os.path.join(out_dir, "results.csv"), index=False)
    consistency(blocks, logger).round(5).to_csv(
        os.path.join(out_dir, "consistency.csv"), index=False
    )
    grid = kappa_grid(blocks)
    grid.round(5).to_csv(os.path.join(out_dir, "kappa_grid.csv"), index=False)

    logger.info("\n=== kappa by contrast ===\n" + grid.round(3).to_string(index=False))
    logger.info("\n=== Result ===\n" + results.round(4).to_string(index=False))
    logger.info(f"\nWrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
