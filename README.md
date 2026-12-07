# Factuality Evaluation Pipelines: FActScore & SAFE

Both pipelines in this workspace are ready to run on your system right now. Once you install the dependencies and set your API keys, you can execute either script directly to generate responses, break them into atomic claims, verify factual accuracy, and inspect structured JSON outputs.

## Research Sources & Where These Pipelines Come From

These implementations are based on two research papers on fine-grained and long-form LLM factuality evaluation:

* **FActScore Pipeline:** Based on *FActScore: Fine-grained atomic evaluation of factual precision in long form text generation* by Sewon Min et al. (EMNLP 2023, `arXiv:2305.14251`), which breaks long-form model generations into atomic facts and evaluates factual precision at the claim level.
* **SAFE & LongFact Pipeline (`Safe_2_longfact.py`):** Based on *Long-form factuality in large language models* by Jerry Wei et al. (NeurIPS 2024, `arXiv:2403.18802`), which introduces **LongFact** prompts, the **Search-Augmented Factuality Evaluator (SAFE)** pipeline (decontextualizing facts, filtering prompt relevance, querying web search, and classifying `Supported` / `Contradicted` / `Not Enough Info`), and **F1@K** metrics (and compares SAFE's accuracy and cost against human FActScore annotations).

## Before Running Either Code

Complete these steps on your system before running either script:

1. **Install Python & Dependencies**
   Make sure you have Python 3.9+ installed, then install the required packages:

   ```
   pip install requests spacy
   
   ```

   *(If you use PDF export features in your scripts, also install `fpdf2` or `reportlab` as needed.)*

2. **Download the spaCy English Model**
   Both pipelines use `spaCy` (`en_core_web_sm`) to split generated text into sentences:

   ```
   python -m spacy download en_core_web_sm
   
   ```

3. **Set Required Environment Variables**
   Both scripts use **OpenRouter** (`meta-llama/llama-3.3-70b-instruct`), and the **SAFE** pipeline also uses **Serper** for live Google Search queries:

   ```
   export OPENROUTER_API_KEY="your_openrouter_api_key"
   export SERPER_API_KEY="your_serper_api_key"
   
   ```

   *(On Windows PowerShell, use `$env:OPENROUTER_API_KEY="your_key"` and `$env:SERPER_API_KEY="your_key"`.)*

## Pipeline 1: FActScore Cricket Demo Pipeline

Evaluates fine-grained factual precision on cricket-related prompts using atomic fact extraction and verification (following the FActScore framework by Min et al., 2023).

### What the Code Involves & Does

* **Prompting & Generation:** Sends cricket prompts to an LLM via OpenRouter to generate long-form responses.

* **Sentence & Atomic Fact Breakdown:** Segments responses into sentences with `spaCy` and prompts the LLM to extract individual, self-contained atomic facts.

* **Fact Verification & Scoring:** Evaluates each atomic claim for factual support and computes precision-style factuality metrics across the generated claims.

* **Output:** Saves detailed claim-level evaluations and summary metrics for inspection.

### How to Run Right Now

```
python factscore_cricket_demo.py

```

## Pipeline 2: SAFE LongFact Pipeline (`Safe_2_longfact.py`)

Implements the **SAFE (Search-Augmented Factuality Evaluator)** workflow on **LongFact**-style prompts (`concept_1` on the water cycle and `object_1` on a microwave oven) from Wei et al. (2024), pairing LLM claim refinement with live web search verification and **F1@K** scoring.

### What the Code Involves & Does

* **Response Generation:** Generates long-form answers (`max_tokens=1000`, `temperature=0.3`) via OpenRouter (`meta-llama/llama-3.3-70b-instruct`) for `LongFact-Concepts` and `LongFact-Objects` prompts.

* **Sentence Splitting & Atomic Fact Extraction:** Uses `spaCy` (`en_core_web_sm`) to split responses into sentences (`len > 10`) and extracts minimal `- ` bulleted atomic facts via the LLM.

* **Decontextualization & Relevance Filtering:** Rewrites each extracted fact to be self-contained using the full response as context, then classifies each refined fact as `Relevant` or `Irrelevant` to the original prompt.

* **Search-Augmented Verification:** Generates a search query for relevant facts, fetches top Google Search results via the **Serper API** (`https://google.serper.dev/search`), and classifies each fact as `Supported`, `Contradicted`, or `Not Enough Info`.

* **Metrics & Logging:** Computes **Precision**, **Recall@K** (against `K = 15`), and **F1@K**, writing all results to `safe_demo_results.json`.

### How to Run Right Now

```
python Safe_2_longfact.py

```