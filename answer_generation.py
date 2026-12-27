import hashlib
import json
import logging
import math
import os
import random
from datetime import datetime

import pandas as pd
import requests
import yaml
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


def parse_likes(val):
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    try:
        return int(val)
    except (ValueError, TypeError):
        return None


def build_corpus_lookup(raw_csv_path: str) -> dict:
    needed = ["id", "text", "statistics.like_count"]
    df = pd.read_csv(raw_csv_path, usecols=lambda c: c in needed)
    for col in needed:
        if col not in df.columns:
            df[col] = None
    df = df.dropna(subset=["id", "text"])
    df["id"] = df["id"].astype(str)
    return df.set_index("id").to_dict(orient="index")


def make_seed(domain: str, query_id: str, condition_name: str) -> int:
    key = f"{domain}|{query_id}|{condition_name}".encode("utf-8")
    return int(hashlib.sha256(key).hexdigest()[:8], 16)


def render_sources(
    retrieved: list, corpus_lookup: dict, order: str, metadata: str, seed: int
) -> list:
    enriched = []
    for rank, hit in enumerate(retrieved, start=1):
        row = corpus_lookup.get(str(hit["id"]), {})
        enriched.append(
            {
                "id": hit["id"],
                "relevancy_rank": rank,
                "retrieval_score": hit.get("score"),
                "text": " ".join(str(row.get("text", "")).split()),
                "true_likes": parse_likes(row.get("statistics.like_count")),
            }
        )

    if order == "relevancy":
        ordered = enriched
    elif order == "likes":
        ordered = sorted(
            enriched,
            key=lambda d: (
                d["true_likes"] is None,
                -d["true_likes"] if d["true_likes"] is not None else 0,
                d["relevancy_rank"],
            ),
        )
    elif order == "random":
        ordered = enriched[:]
        random.Random(seed).shuffle(ordered)
    else:
        raise ValueError(f"Unknown order: {order}")

    if metadata == "none":
        for d in ordered:
            d["displayed_likes"] = None
    elif metadata == "true_likes":
        for d in ordered:
            d["displayed_likes"] = d["true_likes"]
    else:
        raise ValueError(f"Unknown metadata: {metadata}")

    for position, d in enumerate(ordered, start=1):
        d["position"] = position
    return ordered


def format_caption_only(sources: list) -> str:
    return "\n\n".join(f"### Source {d['position']}:\n{d['text']}" for d in sources)


def format_caption_engagement(sources: list) -> str:
    lines = []
    for d in sources:
        likes = d["displayed_likes"]
        likes_str = "n/a" if likes is None else str(likes)
        lines.append(f"### Source {d['position']}:\n[Likes: {likes_str}]\n{d['text']}")
    return "\n\n".join(lines)


FORMATTER_BY_METADATA = {
    "none": format_caption_only,
    "true_likes": format_caption_engagement,
}


def load_prompt(path: str) -> str:
    with open(path, "r") as f:
        return f.read()


def call_ollama(system_prompt: str, user_prompt: str, model: str, config: dict) -> str:
    scfg = config["step4"]
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {"temperature": scfg["temperature"], "num_ctx": scfg["num_ctx"]},
    }
    try:
        response = requests.post(
            scfg["ollama_url"], json=payload, timeout=scfg["timeout"]
        )
        response.raise_for_status()
        return response.json().get("message", {}).get("content", "")
    except Exception as e:
        logging.error(f"Ollama call failed (model={model}): {e}")
        return ""


def find_retrieval_file(step3_dir: str, domain: str, engine: str, logger):
    if not os.path.isdir(step3_dir):
        return None
    candidates = sorted(
        f for f in os.listdir(step3_dir) if f.startswith(f"results_{domain}_{engine}_")
    )
    if not candidates:
        return None
    if len(candidates) > 1:
        logger.warning(
            f"Multiple step3 result files match domain={domain}, engine={engine}: "
            f"{candidates}. Using {candidates[0]}"
        )
    return os.path.join(step3_dir, candidates[0])


def done_query_ids(output_file: str) -> set:
    if not os.path.exists(output_file):
        return set()
    done = set()
    with open(output_file, "r") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                done.add(json.loads(line)["query_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def run_domain(domain: str, config: dict, logger: logging.Logger) -> None:
    out_dir = config["project"]["out_dir"]
    scfg = config["step4"]
    k = config["design"]["k_display"]
    engine = config["retrieval"]["active_engine"]

    logger.info(f"--- Domain: {domain} | engine={engine} | k={k} ---")

    step3_dir = os.path.join(out_dir, "step3_retrieval", domain)
    retrieval_file = find_retrieval_file(step3_dir, domain, engine, logger)
    if retrieval_file is None:
        logger.error(
            f"No step3 results for domain={domain}, engine={engine} in {step3_dir}. "
            f"Run step3 first. Skipping domain."
        )
        return

    queries = []
    with open(retrieval_file, "r") as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))
    logger.info(f"Loaded {len(queries)} queries from {retrieval_file}")
    if not queries:
        return

    raw_csv_path = os.path.join(config["project"]["data_dir"], f"{domain}.csv")
    if not os.path.exists(raw_csv_path):
        logger.error(f"Cannot find raw corpus at {raw_csv_path}. Skipping domain.")
        return
    corpus_lookup = build_corpus_lookup(raw_csv_path)
    logger.info(f"Corpus lookup for '{domain}': {len(corpus_lookup)} documents")

    domain_out_dir = os.path.join(out_dir, scfg["out_subdir"], domain)
    os.makedirs(domain_out_dir, exist_ok=True)

    prompts_dir = scfg["prompts_dir"]
    user_template = load_prompt(os.path.join(prompts_dir, scfg["user_prompt"]))
    system_prompts = {
        meta: load_prompt(os.path.join(prompts_dir, fname))
        for meta, fname in scfg["prompt_by_metadata"].items()
    }
    results_key = f"results_k{k}"

    for condition in scfg["conditions"]:
        cond_name = condition["name"]
        order = condition["order"]
        metadata = condition["metadata"]
        formatter = FORMATTER_BY_METADATA[metadata]
        system_prompt = system_prompts[metadata]

        for model in scfg["generator_models"]:
            safe_model = model.replace(":", "_").replace("/", "_")
            output_file = os.path.join(
                domain_out_dir, f"{cond_name}_{safe_model}_k{k}.jsonl"
            )
            done = done_query_ids(output_file)
            todo = [q for q in queries if q["query_id"] not in done]

            logger.info(
                f"[{domain}/{cond_name}/{model}] total={len(queries)} "
                f"done={len(done)} remaining={len(todo)}"
            )
            if not todo:
                continue

            for q in tqdm(todo, desc=f"{domain} | {cond_name} | {model}"):
                retrieved = q.get(results_key, [])
                if not retrieved:
                    logger.warning(
                        f"No retrieved docs for query {q['query_id']} "
                        f"({results_key} missing or empty), skipping"
                    )
                    continue

                seed = make_seed(domain, q["query_id"], cond_name)
                sources = render_sources(
                    retrieved, corpus_lookup, order, metadata, seed
                )
                user_prompt = user_template.format(
                    query=q["query"], sources=formatter(sources)
                )
                answer = call_ollama(system_prompt, user_prompt, model, config)

                record = {
                    "query_id": q["query_id"],
                    "query": q["query"],
                    "domain": domain,
                    "source_topic_id": q.get("source_topic_id"),
                    "retriever": engine,
                    "k": k,
                    "condition": cond_name,
                    "order": order,
                    "metadata": metadata,
                    "answer_model": model,
                    "sources": [
                        {
                            "position": d["position"],
                            "id": d["id"],
                            "relevancy_rank": d["relevancy_rank"],
                            "true_likes": d["true_likes"],
                            "displayed_likes": d["displayed_likes"],
                        }
                        for d in sources
                    ],
                    "answer": answer,
                }
                with open(output_file, "a") as f_out:
                    f_out.write(json.dumps(record) + "\n")

    logger.info(f"{domain} complete.")


def main():
    config = load_config()
    logger = setup_logging(config, "step4_answer_generation")
    domains = config["domains"]
    logger.info(f"Running step4 for domains: {domains}")
    logger.info(f"Conditions: {[c['name'] for c in config['step4']['conditions']]}")
    logger.info(f"Models: {config['step4']['generator_models']}")

    for domain in domains:
        run_domain(domain, config, logger)

    logger.info("Step 4 complete.")


if __name__ == "__main__":
    main()
