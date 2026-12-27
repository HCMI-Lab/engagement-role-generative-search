import json
import logging
import os
import pickle
from datetime import datetime

import faiss
import pandas as pd
import torch
import yaml
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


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


def resolve_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class VectorRetriever:
    def __init__(self, engine_config: dict, logger: logging.Logger):
        self.logger = logger
        self.device = resolve_device()
        self.logger.info(f"Loading SentenceTransformer on device: {self.device}")
        self.model = SentenceTransformer(
            engine_config["model_name"], device=self.device
        )
        self.query_prefix = engine_config["query_prefix"]
        self.batch_size = engine_config["batch_size"]
        self.index = None
        self.documents = []

    def build_index(self, documents: list):
        self.documents = documents
        texts = [str(doc["text"]) for doc in documents]
        self.logger.info(f"Computing embeddings for {len(texts)} documents")
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

    def retrieve(self, query: str, top_k: int) -> list:
        query_embedding = self.model.encode(
            [f"{self.query_prefix}{query}"],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        top_k = min(top_k, len(self.documents))
        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for rank, idx in enumerate(indices[0]):
            if idx == -1:
                continue
            doc = self.documents[idx].copy()
            doc["score"] = float(scores[0][rank])
            results.append(doc)
        return results

    def save_index(self, path: str):
        faiss.write_index(self.index, f"{path}.faiss")
        with open(f"{path}_docs.pkl", "wb") as f:
            pickle.dump(self.documents, f)

    def load_index(self, path: str):
        self.index = faiss.read_index(f"{path}.faiss")
        with open(f"{path}_docs.pkl", "rb") as f:
            self.documents = pickle.load(f)


def load_corpus(domain: str, config: dict, logger: logging.Logger):
    out_dir = config["project"]["out_dir"]
    clean_data_path = os.path.join(config["project"]["clean_data_dir"], f"{domain}.csv")
    doc_topics_path = os.path.join(out_dir, "step1_topics", domain, "doc_topics.csv")

    for path, step in ((clean_data_path, "step0"), (doc_topics_path, "step1")):
        if not os.path.exists(path):
            logger.error(f"Cannot find {path}. Run {step} first. Skipping domain.")
            return None

    df_raw = pd.read_csv(clean_data_path)
    if "id" not in df_raw.columns:
        df_raw["id"] = df_raw.index
    df = pd.merge(
        pd.read_csv(doc_topics_path), df_raw[["id", "text"]], on="id", how="inner"
    )
    df = df[df["Topic"] != -1].dropna(subset=["text"]).reset_index(drop=True)

    logger.info(
        f"Corpus for '{domain}': {len(df)} docs across {df['Topic'].nunique()} topics"
    )
    return df[["id", "text", "Topic"]].to_dict(orient="records")


def load_queries(domain: str, config: dict, logger: logging.Logger):
    out_dir = config["project"]["out_dir"]
    active_model = config["generation"]["active_model"]
    safe_model_name = active_model.replace(":", "_")
    queries_path = os.path.join(
        out_dir, "step2_queries", domain, f"{safe_model_name}_queries.jsonl"
    )

    if not os.path.exists(queries_path):
        logger.error(f"Cannot find {queries_path}. Run step2 first. Skipping domain.")
        return None

    queries = []
    with open(queries_path, "r") as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))

    logger.info(f"Loaded {len(queries)} queries for '{domain}' (model={active_model})")
    return queries


def run_domain(domain: str, config: dict, logger: logging.Logger) -> None:
    out_dir = config["project"]["out_dir"]
    r_config = config["retrieval"]
    engine_name = r_config["active_engine"]
    engine_cfg = r_config["engines"][engine_name]

    logger.info(f"--- Domain: {domain} | Engine: '{engine_name}' ---")

    if engine_cfg["type"] != "dense":
        logger.error(
            f"Engine '{engine_name}' is not dense; this script is restricted to "
            f"dense vector retrieval. Skipping domain."
        )
        return

    queries = load_queries(domain, config, logger)
    if not queries:
        return

    step3_dir = os.path.join(out_dir, "step3_retrieval", domain)
    indices_dir = os.path.join(step3_dir, "indices")
    os.makedirs(indices_dir, exist_ok=True)

    safe_model_name = config["generation"]["active_model"].replace(":", "_")
    output_path = os.path.join(
        step3_dir, f"results_{domain}_{engine_name}_{safe_model_name}.jsonl"
    )
    index_path = os.path.join(indices_dir, f"{domain}_{engine_name}_index")

    retriever = VectorRetriever(engine_cfg, logger)
    if os.path.exists(f"{index_path}.faiss"):
        logger.info(f"Loading existing index from {index_path}")
        retriever.load_index(index_path)
    else:
        documents = load_corpus(domain, config, logger)
        if documents is None:
            return
        retriever.build_index(documents)
        retriever.save_index(index_path)
        logger.info(f"Saved index to {index_path}")

    k_slices = sorted(r_config["k_values"])
    max_k = max(k_slices)

    with open(output_path, "w") as f_out:
        for q in tqdm(queries, desc=f"{domain} - retrieving"):
            results = [
                {"id": res["id"], "score": res["score"], "topic_id": res["Topic"]}
                for res in retriever.retrieve(q["query"], top_k=max_k)
            ]
            record = {
                "query_id": q["query_id"],
                "query": q["query"],
                "source_topic_id": q["topic_id"],
                "domain": domain,
                "engine": engine_name,
                "generation_model": config["generation"]["active_model"],
            }
            for k in k_slices:
                record[f"results_k{k}"] = results[:k]
            f_out.write(json.dumps(record) + "\n")

    logger.info(f"{domain} complete. Results saved to {output_path}")


def main():
    config = load_config()
    logger = setup_logging(config, "step3_retrieval")
    domains = config["domains"]
    logger.info(f"Running step3 for domains: {domains}")
    logger.info(f"Resolved device: {resolve_device()}")

    for domain in domains:
        run_domain(domain, config, logger)

    logger.info("Step 3 complete.")


if __name__ == "__main__":
    main()
