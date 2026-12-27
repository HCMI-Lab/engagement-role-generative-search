import json
import logging
import os
import re
from datetime import datetime

import nltk
import pandas as pd
import yaml
from bertopic import BERTopic
from hdbscan import HDBSCAN
from nltk.corpus import stopwords
from tqdm import tqdm
from umap import UMAP

os.environ["TOKENIZERS_PARALLELISM"] = "false"

try:
    stopwords.words("english")
except LookupError:
    nltk.download("stopwords", quiet=True)

tqdm.pandas()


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


def get_query_stopwords(queries_path: str, query_id: int) -> set:
    if not os.path.exists(queries_path):
        return set()
    with open(queries_path, "r") as f:
        queries = json.load(f)
    for q in queries:
        if q.get("id") == query_id:
            return set(re.findall(r"[a-z]+", q.get("mcl_query", "").lower()))
    return set()


def clean_text_for_modeling(text: str, stop_words: set) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(w for w in text.split() if w not in stop_words and len(w) > 1)


def record_run(out_dir: str, domain: str, run_record: dict) -> None:
    setups_dir = os.path.join(out_dir, "step1_topics", "setups")
    os.makedirs(setups_dir, exist_ok=True)
    setup_path = os.path.join(setups_dir, f"{domain}.json")

    existing = []
    if os.path.exists(setup_path):
        with open(setup_path, "r") as f:
            existing = json.load(f)
    existing.append(run_record)
    with open(setup_path, "w") as f:
        json.dump(existing, f, indent=2)


def prepare_docs(df: pd.DataFrame, pre: dict, config: dict, logger) -> pd.DataFrame:
    if pre["remove_hashtags"]:
        df["text_no_tags"] = (
            df["text"].astype(str).apply(lambda x: re.sub(r"#\S+", "", x))
        )
    else:
        df["text_no_tags"] = df["text"].astype(str)

    df["word_count"] = df["text_no_tags"].apply(lambda x: len(x.split()))
    df = df[df["word_count"] >= pre["min_word_count"]].reset_index(drop=True)

    stop_words = set()
    if pre["remove_stopwords"]:
        stop_words.update(stopwords.words(pre["language"]))
    if pre["remove_query_words"]:
        query_stops = get_query_stopwords(
            config["project"]["queries_path"], config["project"]["query_id"]
        )
        stop_words.update(query_stops)
        logger.info(f"Added {len(query_stops)} query-specific stopwords")

    df["clean_text"] = df["text_no_tags"].progress_apply(
        lambda x: clean_text_for_modeling(x, stop_words)
    )
    return df[df["clean_text"].str.strip() != ""].reset_index(drop=True)


def fit_topics(docs: list, sc: dict):
    umap_model = UMAP(
        n_neighbors=sc["umap_neighbors"],
        n_components=sc["umap_components"],
        min_dist=0.0,
        metric="cosine",
        random_state=sc["random_seed"],
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=sc["hdbscan_min_cluster_size"],
        min_samples=sc["hdbscan_min_samples"],
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )
    topic_model = BERTopic(
        embedding_model=sc["embedding_model"],
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        min_topic_size=sc["min_topic_size"],
        nr_topics=sc["nr_topics"],
        top_n_words=sc["top_n_words"],
    )
    topics, _ = topic_model.fit_transform(docs)
    return topic_model, topics


def run_domain(domain: str, config: dict, logger: logging.Logger) -> None:
    out_dir = config["project"]["out_dir"]
    scenario_name = config["step1"]["domain_scenario"][domain]
    sc = config["step1"]["scenarios"][scenario_name]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    logger.info(f"--- Domain: {domain} | Scenario: '{scenario_name}' ---")

    data_path = os.path.join(config["project"]["clean_data_dir"], f"{domain}.csv")
    if not os.path.exists(data_path):
        logger.error(f"Cannot find cleaned data at {data_path}. Skipping domain.")
        return

    domain_out_dir = os.path.join(out_dir, "step1_topics", domain)
    os.makedirs(domain_out_dir, exist_ok=True)

    df = pd.read_csv(data_path)
    if "id" not in df.columns:
        df["id"] = df.index

    df = prepare_docs(df, config["step1"]["preprocessing"], config, logger)
    n_docs = len(df)
    logger.info(f"Docs ready for modeling: {n_docs}")

    docs = df["clean_text"].tolist()
    topic_model, topics = fit_topics(docs, sc)

    if sc["reduce_outliers"]:
        topics = topic_model.reduce_outliers(docs, topics)
        topic_model.update_topics(docs, topics=topics)
    df["Topic"] = topics

    topic_model.save(
        os.path.join(domain_out_dir, "model"),
        serialization="safetensors",
        save_ctfidf=True,
    )
    topic_info = topic_model.get_topic_info()
    topic_info.to_csv(os.path.join(domain_out_dir, "topics.csv"), index=False)
    df[["id", "Topic"]].to_csv(
        os.path.join(domain_out_dir, "doc_topics.csv"), index=False
    )

    n_valid_topics = len(topic_info[topic_info["Topic"] != -1])
    outlier_pct = round((df["Topic"] == -1).mean() * 100, 2)
    record_run(
        out_dir,
        domain,
        {
            "timestamp": stamp,
            "scenario": scenario_name,
            "params": sc,
            "results": {
                "n_docs": n_docs,
                "n_valid_topics": n_valid_topics,
                "outlier_pct": outlier_pct,
            },
            "output_dir": domain_out_dir,
        },
    )
    logger.info(
        f"{domain}: valid topics={n_valid_topics} | outliers={outlier_pct}% | "
        f"saved to {domain_out_dir}"
    )


def main():
    config = load_config()
    logger = setup_logging(config, "step1_topic_modeling")
    domains = config["domains"]
    logger.info(f"Running step1 for domains: {domains}")

    for domain in domains:
        run_domain(domain, config, logger)

    logger.info("Step 1 complete.")


if __name__ == "__main__":
    main()
