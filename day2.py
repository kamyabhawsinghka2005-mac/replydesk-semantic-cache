"""Benchmark warm lookup latency and save actual negation-guard examples."""
import csv
from statistics import mean
from time import perf_counter

from support_cache import ROOT, ENCODER, SentenceTransformer, faiss, lookup, negated, public_faqs

THRESHOLDS = (0.75, 0.80, 0.85, 0.90, 0.95)


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    faqs = public_faqs(ROOT / "data/faqs.csv")
    with (ROOT / "data/test.csv").open(encoding="utf-8") as file:
        tests = list(csv.DictReader(file))
    ids = {r["id"] for r in faqs}
    if len(tests) != 100 or not all(r["expected"] in ids | {"none"} for r in tests):
        raise ValueError("Expected 100 labeled questions matching the reviewed FAQ snapshot.")
    model = SentenceTransformer(ENCODER, device="cpu")
    def embed(question):
        return model.encode([question], normalize_embeddings=True, show_progress_bar=False)
    vectors = model.encode([r["question"] for r in faqs], normalize_embeddings=True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    polarity = [negated(f["question"]) for f in faqs]
    summary, decisions = [], []
    lookup("Warm up", embed("Warm up"), index, polarity, 0.75)
    for threshold in THRESHOLDS:
        hits = false_hits = 0
        times = []
        for row in tests:
            question = row["question"]
            start = perf_counter()
            position, score, reason = lookup(question, embed(question), index, polarity, threshold)
            predicted = "none" if position is None else faqs[position]["id"]
            elapsed = (perf_counter() - start) * 1000
            times.append(elapsed)
            hits += position is not None
            false_hits += position is not None and predicted != row["expected"]
            decisions.append(dict(threshold=threshold, **row, predicted=predicted, reason=reason,
                                  similarity=round(score, 5), lookup_ms=round(elapsed, 3)))
        summary.append(dict(threshold=threshold, hits=hits, hit_rate_pct=100*hits/len(tests),
                            false_hits=false_hits, avg_lookup_ms=round(mean(times), 2)))
        print(summary[-1], flush=True)
    out = ROOT / "day2_results"
    out.mkdir(exist_ok=True)
    write_rows(out / "threshold_sweep.csv", summary)
    write_rows(out / "decisions.csv", decisions)
    winner = min(summary, key=lambda r: (r["false_hits"], -r["hits"], -r["threshold"]))
    print("Selected threshold:", winner["threshold"])
    examples = []
    for q in ["How do I not track my shipment?", "Can you not gift wrap my order?",
              "Do you not ship outside India?", "How can I not delete my account?",
              "How do I not apply a discount code?"]:
        vector = embed(q)
        _, score, reason = lookup(q, vector, index, polarity, winner["threshold"])
        if reason == "negation":
            _, indices = index.search(vector, 1)
            examples.append(dict(question=q, nearest=faqs[int(indices[0,0])]["question"],
                                 similarity=round(score, 4), decision="MISS", reason=reason))
        if len(examples) == 3:
            break
    if len(examples) < 2:
        raise ValueError("Fewer than two negation examples passed the similarity threshold.")
    write_rows(out / "negation_examples.csv", examples)


if __name__ == "__main__":
    main()
