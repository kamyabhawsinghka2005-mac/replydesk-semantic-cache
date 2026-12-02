"""Paired warm, read-only benchmark. Both paths use identical policy retrieval."""
import csv
from time import perf_counter
from statistics import mean

from support_cache import (ROOT, ENCODER, THRESHOLD, SentenceTransformer, faiss, generate,
                           lookup, negated, np, public_faqs)


def main():
    faqs = public_faqs(ROOT / "data/faqs.csv")
    with (ROOT / "data/test.csv").open(encoding="utf-8") as file:
        tests = list(csv.DictReader(file))
    model = SentenceTransformer(ENCODER, device="cpu")
    vectors = model.encode([f["question"] for f in faqs], normalize_embeddings=True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    polarity = [negated(f["question"]) for f in faqs]

    def ask(q, cached):
        start = perf_counter()
        v = model.encode([q], normalize_embeddings=True)
        pos = None
        if cached:
            pos, _, _ = lookup(q, v, index, polarity, THRESHOLD)
        if pos is None:
            candidates = np.argsort(-(vectors @ v[0]))[:3]
            answer, tokens = generate(q, [faqs[i] for i in candidates])
        else:
            answer, tokens = faqs[pos]["answer"], 0
        return (perf_counter()-start)*1000, int(pos is None), ("none" if pos is None else faqs[pos]["id"]), tokens

    ask("What is your delivery policy?", False)
    rows = []
    for i, test in enumerate(tests):
        record = dict(test)
        for mode in (("before", "after") if i % 2 == 0 else ("after", "before")):
            ms, calls, predicted, tokens = ask(test["question"], mode == "after")
            record.update({mode+"_ms": round(ms, 3), mode+"_calls": calls,
                           mode+"_prediction": predicted, mode+"_tokens": tokens})
        rows.append(record)
        if len(rows) % 10 == 0:
            print(f"{len(rows)}/{len(tests)} complete", flush=True)
    directory = ROOT / "day3_results"
    directory.mkdir(exist_ok=True)
    with (directory/"before_after.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for mode in ("before", "after"):
        print(mode, sum(r[mode+"_calls"] for r in rows), "calls;",
              round(mean(r[mode+"_ms"] for r in rows),2), "ms average")


if __name__ == "__main__":
    main()
