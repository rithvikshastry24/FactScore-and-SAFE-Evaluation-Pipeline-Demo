# FActScore Cricket World Cup Final Demo

A compact prototype pipeline for evaluating factual precision in LLM-generated summaries using atomic claim decomposition and evidence verification against a local knowledge base.

## Attached Files
- `FactScore_Cricket_WC.py` — End-to-end script that generates match summaries (`openai/gpt-oss-20b` via Groq), splits text with `spaCy`, extracts self-contained atomic claims, verifies each claim strictly against topic evidence (`TRUE`/`FALSE`), computes raw and length-penalized FActScore ($\gamma = 10$), and saves outputs.
- `cricket_knowledge_base.json` — Reference passages covering four finals (1983 CWC, 2007 ICC World T20, 2011 CWC, and 2024 Men's T20 World Cup).
- `per_topic_factscore_results.json` — Sample evaluation output recording generated summaries, per-claim verdicts, and per-topic scores.

## Setup & Run
1. Install dependencies: `pip install openai spacy` and download `en_core_web_sm`.
2. Set `GROQ_API_KEY` as an environment variable.
3. Run `python FactScore_Cricket_WC.py` (results are written to `factscore_results/per_topic_factscore_results.json`).
