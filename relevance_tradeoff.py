import logging
import os
from datetime import datetime

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import yaml

SWAP_CONTRASTS = [("C1_vs_C3", "C1", "C3"), ("C1_vs_C4", "C1", "C4")]
SWAP_VARS = [
    ("engagement", "log_likes", "log_likes_wz"),
    ("relevance", "relevance_score", "rel_score_z"),
]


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


def load(csv_path, shown_conds, k_display, logger):
    logger.info(f"Reading: {csv_path}")
    df = pd.read_csv(
        csv_path, dtype={"query_id": str, "query_key": str, "source_id": str}
    )
    df["model"] = df["answer_model"]
    df["cond"] = df["condition"].str[:2]
    for c in ("position", "likes", "relevance_score", "cited"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["cited"] = (df["cited"].fillna(0) > 0).astype(int)

    df["likes_shown"] = df["cond"].isin(shown_conds)
    df["log_likes"] = np.log1p(df["likes"])
    df["log_likes_wz"] = within_query_z(df, "log_likes")
    df["rel_score_z"] = within_query_z(df, "relevance_score")

    df["norm_position"] = (df["position"] - 1) / (k_display - 1)
    m, s = df["norm_position"].mean(), df["norm_position"].std(ddof=0)
    df["norm_position_z"] = (df["norm_position"] - m) / (s or 1.0)

    blocks = df.groupby(["query_id", "model"], observed=True)["cond"].nunique()
    logger.info(
        f"{len(df)} rows | {df['query_id'].nunique()} queries | "
        f"{len(blocks)} (query, model) blocks"
    )
    return df


def tidy(res, label, exp):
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
    if exp:
        out["odds_ratio"] = np.exp(out["estimate"])
        out["or_low"] = np.exp(out["ci_low"])
        out["or_high"] = np.exp(out["ci_high"])
    return out


def fit_gee(data, formula, family):
    return smf.gee(
        formula,
        groups="query_id",
        data=data.sort_values("query_id"),
        family=family,
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit(maxiter=200)


def fit_m4(df, ref_m, out_dir, logger):
    f4 = (
        "cited ~ norm_position_z + rel_score_z * C(likes_shown) "
        "+ log_likes_wz:C(likes_shown) "
        f"+ C(model, Treatment('{ref_m}')) + C(domain)"
    )
    d = df.dropna(subset=["cited", "norm_position_z", "rel_score_z", "log_likes_wz"])
    res = fit_gee(d, f4, sm.families.Binomial())
    tab = tidy(res, "M4_rel_x_shown", True)

    names = list(res.params.index)
    inter = next(
        (n for n in names if n.startswith("rel_score_z:") and "True" in n), None
    )
    if inter is not None:
        L = np.zeros(len(names))
        L[names.index("rel_score_z")] = 1.0
        L[names.index(inter)] = 1.0
        tt = res.t_test(L)
        est = float(np.ravel(tt.effect)[0])
        se = float(np.ravel(tt.sd)[0])
        lo, hi = est - 1.959964 * se, est + 1.959964 * se
        tab = pd.concat(
            [
                tab,
                pd.DataFrame(
                    [
                        {
                            "model": "M4_rel_x_shown",
                            "term": "rel_score_z_shown",
                            "estimate": est,
                            "std_err": se,
                            "z": float(np.ravel(tt.tvalue)[0]),
                            "p_value": float(np.ravel(tt.pvalue)[0]),
                            "ci_low": lo,
                            "ci_high": hi,
                            "odds_ratio": np.exp(est),
                            "or_low": np.exp(lo),
                            "or_high": np.exp(hi),
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
    tab.round(5).to_csv(os.path.join(out_dir, "m4_interaction.csv"), index=False)
    logger.info(f"M4 fitted (n={len(d)})")
    logger.info(
        "\n=== M4 interaction ===\n"
        + tab[tab["term"].str.contains(r"rel_score_z|log_likes_wz")][
            [
                "term",
                "estimate",
                "std_err",
                "odds_ratio",
                "or_low",
                "or_high",
                "p_value",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    return tab


def signflip_p(gaps, n_perm, rng):
    g = np.asarray(gaps, dtype=float)
    g = g[~np.isnan(g)]
    n = g.size
    if n < 5:
        return np.nan, (float(g.mean()) if n else np.nan), n
    obs = float(g.mean())
    null = (rng.choice([-1.0, 1.0], size=(n_perm, n)) * g).mean(axis=1)
    p = (1.0 + int(np.sum(np.abs(null) >= abs(obs)))) / (n_perm + 1.0)
    return float(p), obs, n


def swap_gaps(df, ca, cb, k_display):
    sub = df[df["cond"].isin([ca, cb])].copy()
    wide = sub.pivot_table(
        index=["domain", "model", "query_id", "source_id"],
        columns="cond",
        values="cited",
        aggfunc="max",
    ).reset_index()
    wide = wide.dropna(subset=[ca, cb])

    raw_cols = [raw for _, raw, _ in SWAP_VARS]
    z_cols = [z for _, _, z in SWAP_VARS]
    posts = sub.drop_duplicates(["query_id", "source_id"])
    wide = wide.merge(
        posts[["query_id", "source_id"] + raw_cols + z_cols],
        on=["query_id", "source_id"],
        how="left",
    )
    mu = posts.groupby("query_id")[raw_cols].mean()

    pos_cb = sub[sub["cond"] == cb][["query_id", "source_id", "position"]].rename(
        columns={"position": "pos_cb"}
    )
    wide = wide.merge(pos_cb, on=["query_id", "source_id"], how="left")
    wide["prominence"] = k_display - pd.to_numeric(wide["pos_cb"], errors="coerce")

    wide["status"] = np.where(
        (wide[ca] == 0) & (wide[cb] == 1),
        "Added",
        np.where((wide[ca] == 1) & (wide[cb] == 0), "Dropped", None),
    )
    sw = wide[wide["status"].notna()]
    if sw.empty:
        return pd.DataFrame()

    rows = []
    for (dom, mdl, q), cell in sw.groupby(["domain", "model", "query_id"]):
        a = cell[cell["status"] == "Added"]
        d = cell[cell["status"] == "Dropped"]
        has_a, has_d = len(a) > 0, len(d) > 0
        rec = {
            "domain": dom,
            "model": mdl,
            "query_id": q,
            "n_added": len(a),
            "n_dropped": len(d),
        }
        for name, raw, zc in SWAP_VARS:
            for unit, col, mu_q in (
                ("raw", raw, float(mu.loc[q, raw])),
                ("z", zc, 0.0),
            ):
                m_a = a[col].mean() if has_a else np.nan
                m_d = d[col].mean() if has_d else np.nan
                if has_a and has_d:
                    rec[f"{name}_{unit}"] = m_a - m_d
                elif has_a:
                    rec[f"{name}_{unit}"] = m_a - mu_q
                else:
                    rec[f"{name}_{unit}"] = mu_q - m_d
        rec["prominence"] = (
            a["prominence"].mean() - d["prominence"].mean()
            if (has_a and has_d)
            else np.nan
        )
        rows.append(rec)
    return pd.DataFrame(rows)


def summarize_swap(gaps, contrast, n_perm, rng):
    rows = []
    scopes = [("ALL", "ALL", gaps)] + [
        (dom, mdl, g) for (dom, mdl), g in gaps.groupby(["domain", "model"])
    ]
    for dom, mdl, cell in scopes:
        cols = [(f"{n}_{u}", n, u) for n, _, _ in SWAP_VARS for u in ("raw", "z")]
        cols.append(("prominence", "prominence", "slots"))
        for col, value, unit in cols:
            p, obs, n = signflip_p(cell[col].values, n_perm, rng)
            rows.append(
                {
                    "contrast": contrast,
                    "domain": dom,
                    "model": mdl,
                    "value": value,
                    "unit": unit,
                    "n_queries": n,
                    "gap": obs,
                    "perm_p": p,
                }
            )
    return pd.DataFrame(rows)


def run_swaps(df, k_display, n_perm, rng, out_dir, logger):
    all_summ, all_gaps = [], []
    for contrast, ca, cb in SWAP_CONTRASTS:
        gaps = swap_gaps(df, ca, cb, k_display)
        if gaps.empty:
            continue
        gaps.insert(0, "contrast", contrast)
        all_gaps.append(gaps)
        summ = summarize_swap(gaps, contrast, n_perm, rng)
        all_summ.append(summ)

        pooled = summ[summ["domain"] == "ALL"]
        logger.info(f"--- {contrast} (n={len(gaps)}) ---")
        for _, r in pooled.iterrows():
            logger.info(
                f"  {r['value']:>10} [{r['unit']}] = {r['gap']:+.4f} "
                f"(p={r['perm_p']:.4f}, n={int(r['n_queries'])})"
            )

    if not all_summ:
        return
    swap = pd.concat(all_summ, ignore_index=True)
    swap.round(5).to_csv(os.path.join(out_dir, "swap_gaps_summary.csv"), index=False)
    pd.concat(all_gaps, ignore_index=True).round(5).to_csv(
        os.path.join(out_dir, "swap_query_gaps.csv"), index=False
    )


def cited_set_relevance(df, ref_m, out_dir, logger):
    cell = (
        df[df["cited"] == 1]
        .groupby(["domain", "model", "query_id", "cond"])["rel_score_z"]
        .mean()
        .reset_index(name="mean_cited_rel")
    )
    logger.info(
        "\nMean cited-set relevance by condition:\n"
        + cell.groupby("cond")["mean_cited_rel"].mean().round(4).to_string()
    )
    res = fit_gee(
        cell,
        f"mean_cited_rel ~ C(cond) + C(model, Treatment('{ref_m}')) + C(domain)",
        sm.families.Gaussian(),
    )
    tab = tidy(res, "cited_set_relevance", False)
    tab.round(5).to_csv(os.path.join(out_dir, "cited_set_relevance.csv"), index=False)
    logger.info(
        "\n=== Cited-set relevance vs C1 ===\n"
        + tab[tab["term"].str.contains(r"C\(cond\)")][
            ["term", "estimate", "std_err", "ci_low", "ci_high", "p_value"]
        ]
        .round(4)
        .to_string(index=False)
    )
    return tab


def main():
    config = load_config()
    logger = setup_logging(config, "relevance_tradeoff")

    tcfg = config["tradeoff"]
    out_root = config["project"]["out_dir"]
    out_dir = os.path.join(out_root, tcfg["out_subdir"])
    csv_path = os.path.join(out_root, tcfg["input"])
    os.makedirs(out_dir, exist_ok=True)

    k_display = config["design"]["k_display"]
    ref_m = tcfg["reference_model"]
    n_perm = tcfg["n_perm"]
    rng = np.random.default_rng(tcfg["seed"])

    df = load(csv_path, config["design"]["shown_conditions"], k_display, logger)

    fit_m4(df, ref_m, out_dir, logger)
    run_swaps(df, k_display, n_perm, rng, out_dir, logger)
    cited_set_relevance(df, ref_m, out_dir, logger)

    logger.info(f"\nWrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
