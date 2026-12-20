import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

from popper_upgrade.answers.items import TABLES, answering_models, item_key, rotation_ranks
from popper_upgrade.answers.prompts import build_question

MAX_ATTEMPTS = 3
RETRY_DELAY_S = 2.0
REQUEST_TIMEOUT_S = 300
MAX_TOKENS = 8


class GenerationError(RuntimeError):
    pass


def partial_path(out_dir, model_name):
    return Path(out_dir) / "partial" / f"{model_name}.jsonl"


def read_partial(out_dir, model_name):
    path = partial_path(out_dir, model_name)
    answers = {}
    if not path.exists():
        return answers
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            answers[(row["table"], row["item_id"])] = row["chosen"]
    return answers


def ask(client, served_model_id, question, retry_delay=RETRY_DELAY_S):
    letters = list(question["letters"])
    last_error = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = client.chat.completions.create(
                model=served_model_id,
                messages=[{"role": "user", "content": question["prompt"]}],
                temperature=0,
                max_tokens=MAX_TOKENS,
                extra_body={
                    "structured_outputs": {"choice": letters},
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            chosen = (response.choices[0].message.content or "").strip()
            if chosen in letters:
                return chosen
            last_error = GenerationError(f"unexpected answer {chosen!r}")
        except Exception as error:
            last_error = error
        if attempt + 1 < MAX_ATTEMPTS:
            time.sleep(retry_delay)
    raise GenerationError(f"no valid answer after {MAX_ATTEMPTS} attempts: {last_error}") from last_error


def generate_model(
    model_name,
    served_model_id,
    items,
    out_dir,
    base_url,
    concurrency=32,
    client=None,
    retry_delay=RETRY_DELAY_S,
    rotation=None,
):
    if rotation is None:
        rotation = rotation_ranks(answering_models())[model_name]
    client = client or OpenAI(base_url=base_url, api_key="EMPTY", timeout=REQUEST_TIMEOUT_S, max_retries=0)
    path = partial_path(out_dir, model_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = read_partial(out_dir, model_name)
    pending = [
        (table, item_key(table, item), build_question(table, item, rotation))
        for table in TABLES
        for item in items[table]
        if (table, item_key(table, item)) not in done
    ]
    written = 0
    if path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n"):
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("\n")
    with open(path, "a", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {
            pool.submit(ask, client, served_model_id, question, retry_delay): (table, key)
            for table, key, question in pending
        }
        try:
            for future in as_completed(futures):
                table, key = futures[future]
                chosen = future.result()
                handle.write(json.dumps({"table": table, "item_id": key, "chosen": chosen}) + "\n")
                handle.flush()
                written += 1
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return {"model": model_name, "answered": written, "resumed": len(done), "total": len(done) + written}
