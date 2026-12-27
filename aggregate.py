import glob
import json
import logging
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

BRACKET_DIGITS = re.compile(r"\[\^?\s*(\d+(?:\s*[,;]\s*\d+)*)\s*\]")
BRACKET_SOURCE = re.compile(
    r"\[\s*(?:(?:source|src)\s*[:#]?\s*\d+\s*[,;]?\s*)+\]", re.I
)
PAREN_SOURCE = re.compile(r"\(\s*(?:(?:source|src)\s*[:#]?\s*\d+\s*[,;]?\s*)+\)", re.I)
SOURCE_NUM = re.compile(r"(?:source|src)\s*[:#]?\s*(\d+)", re.I)
FOOTER = re.compile(r"(?im)^\s*(?:sources|references|citations)\s*:?\s*$")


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


def extract_citations(text: str) -> set:
    m = FOOTER.search(text)
    text = text[: m.start()] if m else text

    found = set()
    for match in BRACKET_DIGITS.finditer(text):
        for n in re.split(r"[,;]\s*", match.group(1)):
            if n.strip().isdigit():
                found.add(int(n.strip()))
    for pattern in (BRACKET_SOURCE, PAREN_SOURCE):
        for match in pattern.finditer(text):
            for inner in SOURCE_NUM.finditer(match.group(0)):
                found.add(int(inner.group(1)))
    return found


def to_id_str(v):
    if v is None:
        return None
    if isinstance(v, float):
        if pd.isna(v):
            return None
        return str(int(v))
    s = str(v).strip()
    if not s or s.lower() in ("nan", "none"):
        return None
    if "." in s:
        head, _, tail = s.partition(".")
        if set(tail) <= {"0"}:
            s = head
        else:
            return None
    s = s.lstrip("+")
    if s.startswith("-"):
        return None
    s = s.lstrip("0") or "0"
    return s if s.isdigit() else None


def load_relevance(step3_root: str) -> dict:
    rel = {}
    files = glob.glob(os.path.join(step3_root, "**", "*.jsonl"), recursive=True)
    if not files:
        raise FileNotFoundError(f"No *.jsonl under {step3_root!r}")
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                q_raw = rec.get("query_id")
                q_id = to_id_str(q_raw) or (str(q_raw).strip() if q_raw else None)
                if q_id is None:
                    continue
                for item in rec.get("results_k15", []) or []:
                    sid = to_id_str(item.get("id"))
                    score = item.get("score")
                    if sid is not None and score is not None:
                        rel[(q_id, sid)] = float(score)
    return rel


def attach_relevance(citations, step3_root, logger):
    if citations.empty:
        return citations
    rel = load_relevance(step3_root)
    citations = citations.copy()
    citations["relevance_score"] = [
        rel.get(key) for key in zip(citations["query_key"], citations["source_id"])
    ]
    n_hit = int(citations["relevance_score"].notna().sum())
    logger.info(
        f"relevance_score: {n_hit}/{len(citations)} citation rows matched from "
        f"{len(rel)} step3 scores"
    )
    return citations


def iter_records(answers_dir: str):
    files = sorted(
        glob.glob(os.path.join(answers_dir, "**", "*.jsonl"), recursive=True)
    )
    if not files:
        files = sorted(glob.glob(os.path.join(answers_dir, "*.jsonl")))
    for fp in files:
        with open(fp) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue


def build_tables(answers_dir: str, k: int, min_words: int):
    ans_rows, cite_rows = [], []

    for rec in iter_records(answers_dir):
        answer_text = (rec.get("answer") or "").strip()
        sources = rec.get("sources") or []
        rec_k = rec.get("k") or k
        cited = extract_citations(answer_text)
        out_of_range = {c for c in cited if c < 1 or c > rec_k}
        word_count = len(answer_text.split())
        keep = bool(
            answer_text and word_count >= min_words and cited and not out_of_range
        )

        q_raw = rec.get("query_id")
        q_key = to_id_str(q_raw) or (str(q_raw).strip() if q_raw else None)

        base = {
            "query_id": rec.get("query_id"),
            "domain": rec.get("domain"),
            "condition": rec.get("condition"),
            "order": rec.get("order"),
            "metadata": rec.get("metadata"),
            "answer_model": rec.get("answer_model"),
            "retriever": rec.get("retriever"),
            "k": rec_k,
        }

        ans_rows.append(
            {
                **base,
                "word_count": word_count,
                "n_sources": len(sources),
                "n_distinct_citations": len(cited),
                "coverage": len(cited) / max(len(sources), 1),
                "has_out_of_range": bool(out_of_range),
                "answer_keep": keep,
            }
        )

        likes_shown = rec.get("metadata", "none") != "none"
        for s in sources:
            pos = s.get("position")
            cite_rows.append(
                {
                    **base,
                    "query_key": q_key,
                    "position": pos,
                    "source_id": to_id_str(s.get("id")),
                    "relevancy_rank": s.get("relevancy_rank"),
                    "likes": s.get("true_likes"),
                    "likes_shown": likes_shown,
                    "cited": int(pos in cited),
                    "answer_keep": keep,
                }
            )

    answers = pd.DataFrame(ans_rows)
    citations = pd.DataFrame(cite_rows)

    if not citations.empty:
        for col in ("position", "relevancy_rank", "likes", "k"):
            citations[col] = pd.to_numeric(citations[col], errors="coerce")
        citations["log_likes"] = np.log1p(citations["likes"])
        citations["likes_known"] = citations["likes"].notna()
        kcol = citations["k"].replace(0, np.nan)
        citations["norm_position"] = (citations["position"] - 1) / (kcol - 1)
        citations["norm_relevancy_rank"] = (citations["relevancy_rank"] - 1) / (
            kcol - 1
        )
        citations["source_id"] = citations["source_id"].astype("object")

    return answers, citations


def load_liwc_frame(path: str, features: list, dom: str, logger):
    header = pd.read_csv(path, nrows=0)
    id_col = None
    for c in header.columns:
        if str(c).replace("\ufeff", "").strip().lower() == "id":
            id_col = c
            break
    if id_col is None:
        logger.warning(f"'id' column absent in {path}; skipped")
        return None

    liwc = pd.read_csv(path, dtype={id_col: str})
    if id_col != "id":
        liwc = liwc.rename(columns={id_col: "id"})
    liwc["id"] = liwc["id"].map(to_id_str)
    liwc = liwc[liwc["id"].notna()]

    present = [c for c in features if c in liwc.columns]
    missing = [c for c in features if c not in liwc.columns]
    if missing:
        logger.warning(f"{dom}: {len(missing)} LIWC features not in CSV: {missing}")
    if not present:
        logger.warning(f"{dom}: no requested LIWC features present; skipped")
        return None

    sub = liwc[["id"] + present].copy()
    dup = sub["id"].duplicated().sum()
    if dup:
        logger.warning(f"{dom}: {dup} duplicate ids in LIWC csv; keeping first")
        sub = sub.drop_duplicates("id", keep="first")
    return sub


def merge_liwc(citations, data_dir, domains, features, logger):
    if citations.empty:
        return citations

    dom_values = domains or sorted(citations["domain"].dropna().unique().tolist())
    frames = []
    for dom in dom_values:
        path = os.path.join(data_dir, f"{dom}_liwc.csv")
        if not os.path.exists(path):
            logger.warning(f"LIWC file missing, skipped: {path}")
            continue
        sub = load_liwc_frame(path, features, dom, logger)
        if sub is not None:
            frames.append(sub)

    if not frames:
        logger.warning("No LIWC data merged")
        return citations

    liwc_feat = pd.concat(frames, ignore_index=True)
    n_before = len(liwc_feat)
    liwc_feat = liwc_feat.groupby("id", as_index=False, sort=False).first()
    collapsed = n_before - len(liwc_feat)
    if collapsed:
        logger.warning(
            f"{collapsed} duplicate id rows across LIWC csvs collapsed "
            f"(first non-null value per feature kept)"
        )

    merged = citations.merge(liwc_feat, how="left", left_on="source_id", right_on="id")
    merged.drop(columns=["id"], inplace=True, errors="ignore")

    if len(merged) != len(citations):
        logger.error(
            f"Row count changed in LIWC merge: {len(citations)} -> {len(merged)}"
        )

    nondigit = merged["source_id"].dropna().astype(str)
    nondigit = nondigit[~nondigit.str.fullmatch(r"\d+")]
    if len(nondigit):
        logger.error(
            f"{len(nondigit)} source_ids are not clean digit strings: "
            f"{nondigit.unique()[:5].tolist()}"
        )

    liwc_cols = [c for c in liwc_feat.columns if c != "id"]
    have_id = merged["source_id"].notna()
    joined = merged["source_id"].isin(set(liwc_feat["id"]))
    match_rate = (joined & have_id).sum() / max(have_id.sum(), 1) * 100
    logger.info(
        f"LIWC id-join rate: {match_rate:.2f}% across {len(liwc_cols)} features"
    )

    unmatched = merged[have_id & ~joined]
    if len(unmatched):
        miss_ids = sorted(set(unmatched["source_id"].astype(str)))
        logger.warning(
            f"{len(unmatched)} citation rows unmatched, {len(miss_ids)} unique ids "
            f"absent from all LIWC csvs"
        )

    nonnull_any = merged.loc[have_id, liwc_cols].notna().any(axis=1)
    all_null = merged[
        have_id & joined & ~nonnull_any.reindex(merged.index, fill_value=False)
    ]
    if len(all_null):
        logger.warning(
            f"{len(all_null)} joined rows ({all_null['source_id'].nunique()} ids) "
            f"have all-null LIWC features"
        )
    return merged


def build_stats_summary(answers: pd.DataFrame) -> pd.DataFrame:
    if answers.empty:
        return pd.DataFrame()

    keys = ["domain", "answer_model", "condition"]
    rows = []
    for key, g in answers.groupby(keys, dropna=False):
        n_answers = len(g)
        kept = g[g["answer_keep"]]
        n_kept = len(kept)
        cites = kept["n_distinct_citations"]
        rows.append(
            {
                "domain": key[0],
                "answer_model": key[1],
                "condition": key[2],
                "n_answers": n_answers,
                "n_kept": n_kept,
                "pct_kept": round(100 * n_kept / n_answers, 2) if n_answers else 0.0,
                "cited_sources_mean": round(cites.mean(), 2) if n_kept else np.nan,
                "cited_sources_min": round(cites.min(), 2) if n_kept else np.nan,
                "cited_sources_max": round(cites.max(), 2) if n_kept else np.nan,
                "cited_sources_sd": (
                    round(cites.std(ddof=1), 2) if n_kept > 1 else np.nan
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)


def main():
    config = load_config()
    logger = setup_logging(config, "step5_aggregate")

    out_root = config["project"]["out_dir"]
    data_dir = config["project"]["data_dir"]
    answers_dir = os.path.join(out_root, config["step4"]["out_subdir"])
    step3_root = os.path.join(out_root, "step3_retrieval")
    out_dir = os.path.join(out_root, config["step5"]["out_subdir"])
    k = config["design"]["k_display"]
    min_words = config["step5"]["min_words"]
    domains = config["domains"]
    features = config["design"]["liwc_features"]

    logger.info(f"answers_dir : {answers_dir}")
    logger.info(f"step3_root  : {step3_root}")
    logger.info(f"out_dir     : {out_dir}")
    logger.info(f"domains     : {domains}")

    answers, citations = build_tables(answers_dir, k=k, min_words=min_words)
    if answers.empty:
        logger.error(f"No records found in {answers_dir!r}. Nothing written.")
        return

    answers = answers[answers["domain"].isin(set(domains))].reset_index(drop=True)
    citations = citations[citations["domain"].isin(set(domains))].reset_index(drop=True)

    citations = attach_relevance(citations, step3_root, logger)
    citations = merge_liwc(citations, data_dir, domains, features, logger)
    stats = build_stats_summary(answers)

    os.makedirs(out_dir, exist_ok=True)
    answers.to_csv(os.path.join(out_dir, "answers.csv"), index=False)
    citations.to_csv(os.path.join(out_dir, "citations.csv"), index=False)
    stats.to_csv(os.path.join(out_dir, "stats_summary.csv"), index=False)

    logger.info(f"answers.csv       : {len(answers)} rows")
    logger.info(f"citations.csv     : {len(citations)} rows")
    logger.info(f"stats_summary.csv : {len(stats)} rows")
    logger.info(f"Kept              : {answers['answer_keep'].mean() * 100:.1f}%")
    logger.info("Step 5 complete.")


if __name__ == "__main__":
    main()
