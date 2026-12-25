# Help Centre Answer Bot

An offline, source-grounded question-answering system for the Tech Ahir AI/ML Intern assignment (Problem 3). It reads the supplied help-centre Markdown articles and answers all questions in the supplied CSV. Every supported answer is backed by article IDs; uncertain questions are explicitly marked as not fully answered.

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python bot.py
python -m unittest -v test_bot.py
```

Place the employer-provided data in the following layout before running (the private input data is not intended for a public repository):

```text
data/
  articles/
    A01.md ... A40.md
  questions.csv
bot.py
test_bot.py
requirements.txt
answers.csv
README.md
```

Alternatively, pass the input paths explicitly:

```bash
python bot.py --articles path/to/articles --questions path/to/questions.csv --output answers.csv
python bot.py --ask "How much is the 300 Mbps plan?"
```

No API key, paid LLM, GPU or separate database is required. No web server is needed for the command line. The optional web app runs on a local Streamlit server.

## Web app

```bash
streamlit run app.py
```

Open http://localhost:8501. The app has three tabs: ask a question (with cited source articles), answer a CSV and download the results, and browse all articles, including replaced versions. It needs `data/articles/` to be present.

With Docker (the image includes `data/`, so do not publish it):

```bash
docker build -t help-bot .
docker run -p 8501:8501 help-bot
```

## Implementation

1. **Ingestion:** read each Markdown file, parse the article ID, title, updated date and body.
2. **Version control:** identify overlapping article topics (pricing, installation and vacation mode) and keep the most recently updated article in each topic. The old documents are not searched.
3. **Retrieval:** build an ML-based TF-IDF index using word unigrams/bigrams, titles, article content and domain aliases. Rank active articles by cosine similarity. Explicit domain intent routing is used for known policies (including multi-document questions); retrieval handles unfamiliar paraphrases when the confidence score and runner-up gap are high enough.
4. **Grounding:** the answer composer extracts policy text from the selected articles rather than generating unsupported text. It combines evidence for multi-article questions and performs arithmetic for pricing/discount questions using source values.
5. **Guardrails:** this is a read-only bot. It cannot upgrade a plan, disclose private customer data, remove fees or promise compensation. Unsupported requests and unknown facts abstain; live outage status is unavailable and the bot directs the customer to the stated app.
6. **Batch/output:** iterate through the questions, write one row per ID to `answers.csv` with `id,answer,article_ids` (semicolon-separated IDs), and print the answered/unanswered counts. No source IDs are invented.

Examples from the provided policy corpus:

| Question | Grounded result | Source |
| --- | --- | --- |
| Price of 300 Mbps plan? | Rs 899/month before GST | A01 |
| Installation fee? | Rs 500 unless waived under the stated conditions | A08 |
| Senior discount on Plus? | Rs 809.10/month before tax for eligible monthly plan customers | A01;A31 |
| Max plan + static IP? | Rs 1,699/month before tax | A01;A21 |
| Supports IPv6? | Not covered by the articles | None |

## Results

Actual local execution on the supplied dataset:

- 40 input articles, 37 active versions after resolving three policy conflicts.
- 60 output rows, 60 unique IDs.
- 51 questions answered or given a supported policy-based refusal; 9 lacking sufficient evidence for a complete answer (some have partial guidance).
- All 11 engine tests passed (`test_app.py` adds a web app smoke test). The tests cover output completeness, valid citations, recent policy selection, retrieval, unsupported questions, privacy, unsafe promises, and multi-source arithmetic.

These counts are **not an accuracy percentage**. No official ground-truth answer file was provided. The counts describe the system's own coverage and the tests demonstrate selected behaviors.

## Design note: production at 30,000 chats/day

- **Versioned knowledge ingestion.** Load articles into a searchable store and retain source IDs, effective dates, and revision history. Review policy changes and mark superseded records explicitly; automatically re-index on updates.
- **Retrieval service.** Start with sparse keyword retrieval and a semantic embedding index if coverage requires it. Use metadata filters, top-k retrieval and reranking; monitor relevance, retrieval latency, and the share of searches that lack supporting evidence.
- **Grounded, read-only answers.** Render only supported facts with citations and enforce domain policy checks for refunds, fees, account changes and sensitive data. Abstain or hand off to an authorized human when evidence is missing, conflicting or a request requires live account state.
- **Horizontal scaling and reliability.** Serve stateless API workers behind a load balancer. At 30,000 chats/day the average is about 0.35 chats/second; size for peak arrivals and multi-turn traffic, not just that average. Cache safe, version-keyed FAQ results; add timeouts, bounded retries, rate limits and health checks.
- **Measure answer quality.** Maintain a human-reviewed evaluation set with expected article IDs and answers, including unanswerable, conflicting, multi-source, and adversarial cases. Track retrieval recall@k, citation correctness, grounded answer accuracy, false promises, and false-positive/false-negative abstention. Sample and review production conversations using privacy-preserving logs and customer feedback.
- **Safe release and monitoring.** Validate changes in CI against regression cases, run shadow/canary deployments, track p95 response latency and failures, and rollback regressions. Route low-confidence or flagged cases to support; update the evaluation set from confirmed failures and log the article version used.

## Limitations and improvements

This is a domain-specific, offline retrieval-plus-extraction baseline, not a trained neural LLM. The routing rules and version relationships deliberately reflect the supplied policy domain. New topics or changes in article structure can require rules and metadata updates. TF-IDF is less effective on unseen paraphrases or multilingual questions; a future semantic retriever and constrained language model could improve coverage but would still require the same grounding, evaluation and safety checks. Similarity scores are not probabilities of correctness. Calculations use current article values; the bot cannot confirm actual account actions or real-time network status.

The raw dataset belongs to the assignment and is excluded from the public repository by default. Obtain it from the original task archive. The generated `answers.csv` contains output IDs, answers and supporting articles, not the original customer questions.
