# Semantic cache for e-commerce support

**Cache hit rate 7% on 100 test questions at threshold 0.75 with 0 false hits; LLM calls down 7%; average latency down from 3,661.16 ms to 3,278.91 ms.**

This local Python project answers English and Hinglish support questions from 30 reviewed FAQs. A matching question gets the saved answer. On a miss, a small local LLM receives the three nearest policies. The app accepts a verbatim policy answer or returns “The available store policy does not specify.”

[Watch the 18-second demo](day3_results/semantic-cache-demo.mp4) · [Read the three original request records](day3_results/gift_wrap.jsonl)

## Request flow

```mermaid
flowchart TD
    Q[Customer question] --> E[Embed and normalize with multilingual MiniLM]
    E --> F[Search eligible FAQs and saved answers in FAISS]
    F --> D{Score at least 0.75 and matching negation?}
    D -->|Hit| H[Return saved answer]
    D -->|Miss| L[Send question and retrieved policies to SmolLM2]
    L --> G[Select approved answer or policy-unspecified response]
    G --> S[Save eligible answer and vector in SQLite with expiry]
    S --> R[Return answer]
```

The live cache excludes expired or unreviewed policies before lookup. When no current policy is available, it returns the policy-unspecified response without generation. Each request logs its decision, similarity, elapsed milliseconds and generation tokens.

## What changed with caching?

The same 100 labeled questions ran through both paths, once per path, with warm local models and the same 30-FAQ snapshot. The baseline retrieved policy context and called the LLM for every request. The cache-enabled path returned seven FAQ answers immediately and generated the other 93. The order of the two paths alternated by question. Rows were timed individually through answer selection, excluding model startup, terminal output and disk writes. The index was held fixed so the labels meant the same thing throughout. [Per-question timings and call counts](day3_results/before_after.csv)

| Across 100 questions | Without cache | With cache |
|---|---:|---:|
| LLM calls | 100 | 93 |
| Mean time to answer | 3,661.16 ms | 3,278.91 ms |

### Why 0.75?

The test set contains 60 paraphrases (one English and one Hinglish per FAQ) and 40 questions outside the FAQ set. A false hit is any accepted FAQ whose ID differs from the expected label, including a hit for a question labeled `none`. The table reports mean **lookup** time with generation disabled. The comparison above includes generation. [Sweep results](day2_results/threshold_sweep.csv) · [500 individual routing decisions](day2_results/decisions.csv)

| Cosine threshold | Hit rate | False hits | Mean lookup |
|---:|---:|---:|---:|
| 0.75 | 7% | 0 | 11.07 ms |
| 0.80 | 3% | 0 | 10.24 ms |
| 0.85 | 0% | 0 | 10.24 ms |
| 0.90 | 0% | 0 | 10.54 ms |
| 0.95 | 0% | 0 | 10.21 ms |

At 0.75 the cache had the most correct hits in the sweep. It recognized 5 of the 30 English paraphrases and 2 of the 30 Hinglish paraphrases. Literal matching after lowercasing and trimming whitespace recognized zero. The semantic cache still missed 53 of the 60 genuine repeats. Zero false hits on this small tuning set is an observation about these examples. A fresh set of real support questions, scored separately for English and Hinglish, would give a better estimate of deployment accuracy.

## Reproduce the demo

From the project directory, run the following in a macOS or Linux terminal. Python 3.14 on Apple silicon was used for the recorded run. The first invocation downloads the models. A new temporary state directory lets the three requests share one cache while keeping previous runs separate.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
demo_state=$(mktemp -d)
python support_cache.py "Can I choose the colour of the gift wrap?" --state-dir "$demo_state"
python support_cache.py "May I pick the colour of my gift wrap?" --state-dir "$demo_state"
python support_cache.py "Can I select the gift wrapping colour myself?" --state-dir "$demo_state"
```

The reviewed policy gives a gift-wrap price and leaves colour choice unspecified. The first request fell below threshold (0.5241), invoked the LLM and saved the policy-unspecified response. The second and third requests returned that same answer with zero generation tokens in **46.30 ms** and **27.94 ms**. The clip replays the logged responses at reading speed. Displayed timings are the application's measured request times after index setup. The CLI also spends time initializing when each process starts.

The demo needs fresh reviewed FAQs. Live source freshness is measured from the modification time of `data/faqs.csv`. After the seven-day window, review the policies against the store's current terms before renewing this timestamp. If text changes, update only the approved question/answer hashes in `data/public_faqs.sha256` after checking the new text contains public policy.

To repeat the measurements, run these in the activated environment. The second command generates real local LLM responses and takes longer.

```bash
python day2.py
OMP_NUM_THREADS=3 python measure_delivery.py
```

## Interview talking points

- **Why semantic caching?** The three demo questions have different text, so a literal question key would miss all three. After the first answer, normalized vector search recognized the next two as requests for the same information. The trade-off is an embedding on each request and the possibility of matching the wrong intent.
- **What does a false hit cost?** A wrong cached policy can sound authoritative. The negated question “Can you not gift wrap my order?” scored 0.921 against “Can you gift wrap my order?” The English/Hinglish negation check rejected it. A word-level guard catches this example, while scope, double negatives and different intents with similar words remain limitations. [Guard examples](day2_results/negation_examples.csv)
- **What changes at scale?** Keep models loaded across requests and move shared vectors, answers and expiry to Redis. Scope each lookup and write to the authenticated tenant. For private answers, use a separate customer scope and verify authorization before retrieval. Share reviewed public FAQs only where the underlying policy is identical. RedisVL supports expiring entries and filtering by metadata. Its cosine threshold uses distance, so a similarity threshold of 0.75 corresponds to distance 0.25 for the same normalized embeddings. Revalidate with traffic before rollout. [RedisVL semantic cache guide](https://docs.redisvl.com/en/latest/user_guide/03_llmcache.html)
- **How do you handle stale or personal answers?** Entries expire within seven days or when their source expires, whichever comes first. A policy revision invalidates derived answers. The shared answer cache admits only reviewed public wording or the fixed fallback. Raw questions still appear in local request logs, so a hosted version would need log redaction and a retention limit.
