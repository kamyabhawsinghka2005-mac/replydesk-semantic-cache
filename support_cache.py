"""Ask one store-support question, caching generated answers across runs."""
import argparse
from functools import lru_cache
import csv
import hashlib
import re
import json
import os
import sqlite3
from pathlib import Path
from time import perf_counter, time

os.environ.setdefault("OMP_NUM_THREADS", "1")
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer
import faiss
import numpy as np

ROOT = Path(__file__).resolve().parent
ENCODER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
GENERATOR = "HuggingFaceTB/SmolLM2-360M-Instruct"
THRESHOLD = 0.75
TTL_DAYS = 7
UNKNOWN = "The available store policy does not specify."
NEGATION = re.compile(r"\b(?:not|no|never|nahi|nahin|nhi|mat|नहीं|मत)\b|n['’]t\b", re.I)


REFUND_TIMING = re.compile(
    r"(?:mera |mujhe )?refund kab (?:tak )?(?:aayega|ayega|aaega|milega)"
    r"(?: mere account (?:mein|me))?"
)


def search_question(question, faqs):
    words = " ".join(question.casefold().strip().rstrip("?!.,।").split())
    if REFUND_TIMING.fullmatch(words):
        return next((r["question"] for r in faqs if r["id"] == "refund_time"), question)
    return question


def negated(question):
    return bool(NEGATION.search(question))


def lookup(question, vector, index, polarity, threshold):
    if not index.ntotal:
        return None, None, "empty"
    scores, positions = index.search(vector, 1)
    position = int(positions[0, 0])
    score = float(scores[0, 0])
    if score < threshold:
        return None, score, "below_threshold"
    if negated(question) != polarity[position]:
        return None, score, "negation"
    return position, score, "match"


def public_faqs(path):
    # Only reviewed, public question/answer pairs can enter the shared index.
    approved = set((path.parent / "public_faqs.sha256").read_text().splitlines())
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    return [r for r in rows if hashlib.sha256(
        (r["question"] + "\n" + r["answer"]).encode()
    ).hexdigest() in approved]



@lru_cache(maxsize=1)
def generation_models():
    return AutoTokenizer.from_pretrained(GENERATOR), AutoModelForCausalLM.from_pretrained(GENERATOR)


def generate(question, faqs):
    policies = [faq["answer"] for faq in faqs]
    context = "\n".join(f"Q: {faq['question']}\nA: {faq['answer']}" for faq in faqs)
    unknown = UNKNOWN
    tokenizer, model = generation_models()
    messages = [
        {"role": "system", "content": f"Copy one policy answer verbatim only if it fully answers the question. Otherwise reply: {unknown}"},
        {"role": "user", "content": "Store policies:\n" + context + f"\nCustomer question: {question}"},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    output = model.generate(**inputs, max_new_tokens=60, do_sample=False)[0]
    answer = tokenizer.decode(output[inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    if not answer:
        raise RuntimeError("The language model returned an empty answer.")
    return answer if answer in policies else unknown, len(output)


@lru_cache(maxsize=1)
def embedding_model():
    return SentenceTransformer(ENCODER, device="cpu")


def ask(question, state_dir, ttl_days=TTL_DAYS):
    state_dir.mkdir(parents=True, exist_ok=True)
    encoder = embedding_model()
    path = ROOT / "data/faqs.csv"
    ttl = ttl_days * 86400
    # The source review date bounds the lifetime of all derived answers.
    source_expiry = path.stat().st_mtime + ttl
    faqs = public_faqs(path) if time() < source_expiry else []
    answers = [r["answer"] for r in faqs]
    allowed_answers = set(answers) | {UNKNOWN}
    polarity = [negated(r["question"]) for r in faqs]
    index = faiss.IndexFlatIP(encoder.get_sentence_embedding_dimension())
    if faqs:
        vectors = encoder.encode([r["question"] for r in faqs], normalize_embeddings=True)
        index.add(vectors)
    with sqlite3.connect(state_dir / "answers.sqlite3") as db:
        # Entries from older schemas have no trusted creation date.
        db.execute("""CREATE TABLE IF NOT EXISTS timed_entries (
            key TEXT PRIMARY KEY, answer TEXT, vector BLOB, negative INTEGER,
            created REAL, expires REAL, source TEXT)""")
        revision = hashlib.sha256(path.read_bytes()).hexdigest()
        now = time()
        db.execute("DELETE FROM timed_entries WHERE expires <= ? OR created + ? <= ? OR source != ?",
                   (now, ttl, now, revision))
        for answer, blob, negative in db.execute("SELECT answer, vector, negative FROM timed_entries"):
            if faqs and answer in allowed_answers:
                index.add(np.frombuffer(blob, dtype=np.float32).reshape(1, -1))
                answers.append(answer)
                polarity.append(bool(negative))
        start = perf_counter()
        search_text = search_question(question, faqs)
        vector = encoder.encode([search_text], normalize_embeddings=True)
        position, similarity, reason = lookup(question, vector, index, polarity, THRESHOLD)
        hit = position is not None
        if hit and search_text != question:
            reason = "reviewed_refund_phrase"
        if hit:
            answer, tokens = answers[position], 0
        elif faqs:
            nearest = np.argsort(-(vectors @ vector[0]))[:3]
            answer, tokens = generate(question, [faqs[i] for i in nearest])
            if answer in allowed_answers and time() < source_expiry:
                key = hashlib.sha256(question.encode()).hexdigest()
                db.execute("INSERT OR REPLACE INTO timed_entries VALUES (?, ?, ?, ?, ?, ?, ?)",
                           (key, answer, vector.tobytes(), negated(question), now,
                            min(now + ttl, source_expiry), revision))
        else:
            answer, tokens = UNKNOWN, 0
        db.commit()
        record = dict(question=question, decision="HIT" if hit else "MISS", reason=reason,
                      similarity=round(similarity, 4) if similarity is not None else None,
                      latency_ms=round((perf_counter()-start)*1000, 2),
                      tokens_used=tokens, answer=answer)
        with (state_dir / "requests.jsonl").open("a", encoding="utf-8") as log:
            print(json.dumps(record, ensure_ascii=False), file=log)
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--state-dir", type=Path, default=ROOT / "cache_state")
    parser.add_argument("--ttl-days", type=int, default=TTL_DAYS)
    args = parser.parse_args()
    if args.ttl_days < 1:
        parser.error("TTL must be at least one day.")
    question = args.question.strip()
    if not question:
        parser.error("Enter a question.")
    print(json.dumps(ask(question, args.state_dir, args.ttl_days), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
