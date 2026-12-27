import json
import logging
import os
import re
import uuid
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


def clean_thinking_output(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return cleaned.strip().strip("`").replace("json\n", "")


def find_balanced_json(text: str, open_char: str, close_char: str):
    start = text.find(open_char)
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == open_char:
            depth += 1
        elif ch == close_char:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def parse_llm_response(text: str) -> tuple:
    text = text.strip()
    if not text:
        return ("empty", None, "model returned empty response")

    first_brace = text.find("{")
    first_bracket = text.find("[")
    if first_brace == -1 and first_bracket == -1:
        return ("failed", None, "no JSON object or array found in response")

    object_first = first_brace != -1 and (
        first_bracket == -1 or first_brace < first_bracket
    )

    if object_first:
        candidate = find_balanced_json(text, "{", "}")
        if candidate is None:
            return ("failed", None, "found '{' but no matching '}'")
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError as e:
            return ("failed", None, f"object JSON decode error: {e.msg} at pos {e.pos}")
        if isinstance(obj, dict) and obj.get("skip") is True:
            return ("skip", obj, None)
        shape = (
            f"keys={list(obj.keys())}"
            if isinstance(obj, dict)
            else f"type={type(obj).__name__}"
        )
        return ("failed", None, f"parsed object is not a skip signal ({shape})")

    candidate = find_balanced_json(text, "[", "]")
    if candidate is None:
        return ("failed", None, "found '[' but no matching ']'")
    try:
        arr = json.loads(candidate)
    except json.JSONDecodeError as e:
        return ("failed", None, f"array JSON decode error: {e.msg} at pos {e.pos}")
    if not isinstance(arr, list):
        return ("failed", None, f"parsed value is not a list: {type(arr).__name__}")
    return ("queries", arr, None)


def call_ollama(prompt: str, config: dict) -> tuple:
    gen = config["generation"]
    payload = {
        "model": gen["active_model"],
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": gen["temperature"]},
    }
    timeout = gen["timeout"]
    response = None
    try:
        response = requests.post(gen["ollama_url"], json=payload, timeout=timeout)
        response.raise_for_status()
        return response.json().get("response", ""), None
    except requests.exceptions.Timeout:
        return "", f"ollama request timed out after {timeout}s"
    except requests.exceptions.ConnectionError as e:
        return "", f"ollama connection error: {e}"
    except requests.exceptions.HTTPError as e:
        status = response.status_code if response is not None else "unknown"
        return "", f"ollama http {status}: {e}"
    except ValueError as e:
        return "", f"ollama returned non-JSON body: {e}"
    except Exception as e:
        return "", f"unexpected error: {type(e).__name__}: {e}"


def resume_state(raw_file: str) -> set:
    if not os.path.exists(raw_file):
        return set()
    latest = {}
    with open(raw_file, "r") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                latest[int(data["topic_id"])] = data.get("outcome")
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
    return {t for t, outcome in latest.items() if outcome in ("queries", "skip")}


def run_domain(domain: str, config: dict, logger: logging.Logger) -> None:
    out_dir = config["project"]["out_dir"]
    scfg = config["step2"]
    active_model = config["generation"]["active_model"]

    logger.info(f"--- Domain: {domain} | Model: '{active_model}' ---")

    doc_topics_path = os.path.join(out_dir, "step1_topics", domain, "doc_topics.csv")
    clean_data_path = os.path.join(config["project"]["clean_data_dir"], f"{domain}.csv")
    for path, step in ((doc_topics_path, "step1"), (clean_data_path, "step0")):
        if not os.path.exists(path):
            logger.error(f"Cannot find {path}. Run {step} first. Skipping domain.")
            return

    df_raw = pd.read_csv(clean_data_path)
    if "id" not in df_raw.columns:
        df_raw["id"] = df_raw.index
    df = pd.merge(
        pd.read_csv(doc_topics_path), df_raw[["id", "text"]], on="id", how="inner"
    )
    df = df[df["Topic"] != -1].dropna(subset=["text"])

    all_topics = df["Topic"].unique().tolist()
    logger.info(f"Loaded {len(df)} docs across {len(all_topics)} valid topics")

    step2_dir = os.path.join(out_dir, "step2_queries", domain)
    os.makedirs(step2_dir, exist_ok=True)
    safe_model_name = active_model.replace(":", "_")
    raw_file = os.path.join(step2_dir, f"{safe_model_name}_raw.jsonl")
    processed_file = os.path.join(step2_dir, f"{safe_model_name}_queries.jsonl")

    done = resume_state(raw_file)
    todo = [t for t in all_topics if t not in done]
    logger.info(
        f"Total topics: {len(all_topics)} | already succeeded: {len(done)} | "
        f"to process: {len(todo)}"
    )
    if not todo:
        return

    with open(scfg["prompt_path"], "r") as f:
        prompt_template = f.read()

    counts = {"queries": 0, "skip": 0, "empty": 0, "failed": 0}

    for topic_id in tqdm(todo, desc=f"{domain} - generating queries"):
        topic_docs = df[df["Topic"] == topic_id]
        sample_size = min(scfg["captions_per_prompt"], len(topic_docs))
        sampled = topic_docs.sample(n=sample_size, random_state=scfg["sample_seed"])
        captions = "\n".join(
            f"[ID: {row['id']}] {row['text']}" for _, row in sampled.iterrows()
        )
        prompt = prompt_template.replace("{domain}", domain).replace(
            "{captions_text}", captions
        )

        raw_response, call_error = call_ollama(prompt, config)
        if call_error is not None:
            outcome, result, error = "failed", None, call_error
        else:
            outcome, result, error = parse_llm_response(
                clean_thinking_output(raw_response)
            )

        with open(raw_file, "a") as f:
            f.write(
                json.dumps(
                    {
                        "topic_id": int(topic_id),
                        "model": active_model,
                        "outcome": outcome,
                        "error": error,
                        "raw_response": raw_response,
                    }
                )
                + "\n"
            )

        counts[outcome] += 1

        if outcome == "queries":
            with open(processed_file, "a") as f:
                for q in result:
                    f.write(
                        json.dumps(
                            {
                                "query_id": uuid.uuid4().hex[:12],
                                "topic_id": int(topic_id),
                                "model": active_model,
                                "query": q.get("query", ""),
                                "source_caption_ids": q.get("relevant_caption_ids", []),
                            }
                        )
                        + "\n"
                    )
        elif outcome == "skip":
            logger.info(
                f"Topic {topic_id} skipped: {result.get('reason', 'no reason given')}"
            )
        elif outcome == "empty":
            logger.warning(f"Topic {topic_id} empty response ({error})")
        else:
            preview = raw_response.replace("\n", " ")[:200]
            logger.warning(
                f"Topic {topic_id} parse failed: {error} | preview: {preview!r}"
            )

    logger.info(
        f"{domain} complete. queries={counts['queries']} | skipped={counts['skip']} | "
        f"empty={counts['empty']} | failed={counts['failed']}"
    )


def main():
    config = load_config()
    logger = setup_logging(config, "step2_query_generation")
    domains = config["domains"]
    logger.info(f"Running step2 for domains: {domains}")

    for domain in domains:
        run_domain(domain, config, logger)

    logger.info("Step 2 complete.")


if __name__ == "__main__":
    main()
