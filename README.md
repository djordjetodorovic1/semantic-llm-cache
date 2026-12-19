# Semantic Cache for LLM Applications

A Python implementation of a **Semantic Cache** positioned in front of a Large Language Model (LLM) using **Qdrant** (local vector database) and the **Google Gemini API**. Instead of relying on exact string matching, the system embeds incoming queries into vectors and reuses cached answers when a semantically similar, non-expired question already exists.

---

## Table of Contents

1. [Project Description](#project-description)
2. [University Assignment Context](#university-assignment-context)
3. [How the System Works](#how-the-system-works)
4. [Technologies Used](#technologies-used)
5. [Project Structure](#project-structure)
6. [Installation and Setup](#installation-and-setup)
7. [Running the Application](#running-the-application)
8. [Running Experiments](#running-experiments)
9. [Testing](#testing)
10. [Experimental Results and Analysis](#experimental-results-and-analysis)
11. [Limitations and Future Improvements](#limitations-and-future-improvements)

---

## Project Description

**Semantic Caching** stores previous question–answer pairs alongside their vector embeddings so that future questions with the same meaning—even when phrased differently—can be answered from the cache without invoking the LLM again.

Traditional exact-match caches fail on natural language because users rarely phrase the same question identically. By comparing semantic meaning via vector similarity, this project addresses two key challenges in LLM applications:

- **Response latency:** Returning a cached answer from local Qdrant avoids waiting for LLM text generation.
- **API cost:** Reducing the number of LLM generation calls lowers overall token and inference costs.

The main objective of this implementation is to build a modular semantic cache pipeline, integrate TTL-based expiration, and evaluate the trade-off between cache hit rate (time/cost savings) and false positive hits across multiple similarity thresholds.

---

## University Assignment Context

This project was developed for the university course **Databases – Advanced Concepts**, under the assignment area **Semantic Caching for reducing costs and latency of LLM applications**.

| Assignment Requirement | How It Is Addressed in This Project |
| :--- | :--- |
| Convert user questions into vector embeddings before calling the LLM | [`src/embeddings.py`](src/embeddings.py) generates 3072-dimensional embeddings using `gemini-embedding-2`. |
| Search a vector database for semantically similar previously asked questions | [`src/qdrant_store.py`](src/qdrant_store.py) queries a local Qdrant collection using cosine distance. |
| Return stored answer when similarity exceeds a configured threshold (`CACHE HIT`) | [`src/semantic_cache.py`](src/semantic_cache.py) compares the top candidate score against the threshold and returns the cached payload without calling the LLM. |
| Call LLM and store new Q&A when no sufficiently similar question exists (`CACHE MISS`) | [`src/semantic_cache.py`](src/semantic_cache.py) calls [`src/llm.py`](src/llm.py) (`gemini-3.1-flash-lite`) and upserts the question, answer, embedding, and timestamps into Qdrant. |
| Evaluate cosine similarity thresholds of `0.80`, `0.85`, `0.90`, and `0.95` | Tested via [`src/experiment_runner.py`](src/experiment_runner.py) (along with `no_cache` baseline). |
| Implement TTL-based cache expiration | Entries store `created_at` and `expires_at` (`DEFAULT_TTL_SECONDS = 86400` s / 24 h); Qdrant search filters out expired points (`expires_at > now`). |
| Prepare a 50-question test set including 20 paraphrased questions | [`tests/test_questions.json`](tests/test_questions.json) contains 50 questions (20 originals, 20 paraphrases, 8 hard negatives, 2 unrelated). |
| Measure time savings and analyze false positive cache hits | Logged in [`results/`](results/) and analyzed in [`notebooks/semantic_cache_analysis.ipynb`](notebooks/semantic_cache_analysis.ipynb). |

---

## How the System Works

1. **User input:** The user submits a question via the CLI or Python API.
2. **Embedding generation:** The question is converted into a 3072-dimensional vector using the Gemini Embedding API.
3. **Vector search:** Qdrant searches the target collection for the single most similar stored question (`limit=1`) whose `expires_at` timestamp is still in the future.
4. **Threshold check:** The returned **cosine similarity** score (ranging from `0.0` to `1.0`, where `1.0` indicates identical vector direction) is compared against the configured threshold (default `0.90`).
5. **CACHE HIT:** If a non-expired candidate has `similarity_score >= threshold`, the cached answer is returned immediately without calling the LLM.
6. **CACHE MISS:** Otherwise, the Gemini LLM generates a new answer. The question, answer, embedding, and TTL metadata (`created_at`, `expires_at` = `created_at + 86400s`) are stored in Qdrant for future queries.

> **Note on API calls:** Generating an embedding still requires an API call to the Gemini Embedding API even when a `CACHE HIT` occurs. The semantic cache eliminates the **LLM generation call**, not the embedding call.

```mermaid
flowchart TD
    A[User Question] --> B[Generate Embedding via Gemini API]
    B --> C["Search Qdrant (Cosine Similarity, expires_at > now)"]
    C --> D{"Candidate found AND score >= threshold?"}
    D -- Yes --> E[Return Cached Answer - CACHE HIT]
    D -- No --> F[Generate Answer via Gemini LLM - CACHE MISS]
    F --> G[Store Question, Answer, Embedding & TTL in Qdrant]
    G --> H[Return Generated Answer]
```

---

## Technologies Used

Exact versions from [`requirements.txt`](requirements.txt) and [`src/config.py`](src/config.py):

- **Python:** 3.12
- **Vector Database:** `qdrant-client==1.20.1` (local persistent mode at `./qdrant_data`)
- **Google Gemini SDK:** `google-genai==3.9.0`
- **Embedding Model:** `gemini-embedding-2` (3072 dimensions)
- **LLM:** `gemini-3.1-flash-lite`

---

## Project Structure

```text
semantic-llm-cache/
├── .env.example                       # Environment variable template
├── requirements.txt                   # Python dependencies
├── README.md                          # Project documentation
├── src/
│   ├── config.py                      # Centralized models, paths, threshold/TTL defaults, Gemini client
│   ├── embeddings.py                  # Gemini Embedding API wrapper
│   ├── llm.py                         # Gemini LLM generation wrapper
│   ├── qdrant_store.py                # Local Qdrant collection setup, upsert, and TTL-filtered search
│   ├── semantic_cache.py              # Core cache coordinator (HIT/MISS logic, thresholds, stats)
│   ├── experiment_runner.py           # Batch runner for semantic_cache and no_cache experiments
│   ├── inspect_cache.py               # Utility script to inspect stored Qdrant cache entries
│   └── main.py                        # CLI entry point
├── tests/
│   ├── test_questions.json            # 50-question evaluation dataset
│   ├── test_embeddings.py             # Unit & optional integration tests for embeddings
│   ├── test_llm.py                    # Unit & optional integration tests for LLM calls
│   ├── test_qdrant.py                 # Unit tests for Qdrant store and TTL filtering
│   ├── test_semantic_cache.py         # Unit tests for HIT/MISS, thresholds, and stats
│   ├── test_matched_question_id.py    # Unit tests for matched_question_id / best_candidate_id
│   └── test_experiment_runner.py      # Unit tests for batch experiment runner and outputs
├── results/                           # Saved CSV and JSON outputs from benchmark runs
└── notebooks/
    └── semantic_cache_analysis.ipynb  # Detailed experimental analysis and plots (in Serbian)
```

- **`tests/`**: Contains unit tests (using mocks/temporary local Qdrant stores), optional integration tests, and the 50-question benchmark dataset ([`tests/test_questions.json`](tests/test_questions.json)).
- **`results/`**: Stores per-question CSV logs and aggregate JSON summaries produced by [`src/experiment_runner.py`](src/experiment_runner.py).
- **`notebooks/`**: Contains [`notebooks/semantic_cache_analysis.ipynb`](notebooks/semantic_cache_analysis.ipynb), which analyzes precision, recall, F1, false positives, similarity distributions, and latency/API savings (written in Serbian).

---

## Installation and Setup

1. **Clone the repository:**

   ```powershell
   git clone https://github.com/djordjetodorovic1/semantic-llm-cache.git
   cd semantic-llm-cache
   ```

2. **Create a Python 3.12 virtual environment:**

   ```powershell
   python -m venv venv
   ```

3. **Activate the virtual environment:**

   ```powershell
   .\venv\Scripts\activate
   ```

4. **Install dependencies:**

   ```powershell
   pip install -r requirements.txt
   ```

5. **Configure environment variables:**

   Create a `.env` file from [`.env.example`](.env.example):

   ```powershell
   Copy-Item .env.example .env
   ```

   Open `.env` and set your Gemini API key:

   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key
   RUN_INTEGRATION_TESTS=0
   ```

---

## Running the Application

Run the CLI from the project root using `python -m src.main`:

- **Interactive mode** (prompts for a question if none is provided):

  ```powershell
  python -m src.main
  ```

- **Single-question mode** (uses default threshold `0.90`):

  ```powershell
  python -m src.main "What is a primary key in a relational database?"
  ```

- **Single-question mode with a custom cosine similarity threshold** (`0.0` to `1.0`):

  ```powershell
  python -m src.main --threshold 0.85 "What is a primary key in a relational database?"
  ```

- **Inspect stored cache entries** in the default `semantic_cache` collection:

  ```powershell
  python -m src.inspect_cache
  ```

---

## Running Experiments

Batch experiments are executed via [`src/main.py`](src/main.py) and [`src/experiment_runner.py`](src/experiment_runner.py). Each Semantic Cache experiment creates a fresh, timestamped Qdrant collection (`semantic_cache_experiment_<threshold>_<timestamp>`) so runs do not interfere with one another.

- **Run with Semantic Cache enabled** (`-test` or `--test`, default threshold `0.90`):

  ```powershell
  python -m src.main -test tests/test_questions.json
  ```

- **Run with specific similarity thresholds** (`0.80`, `0.85`, `0.90`, `0.95`):

  ```powershell
  python -m src.main -test tests/test_questions.json --threshold 0.85
  ```

- **Run without Semantic Cache (`--no-cache` baseline):**

  ```powershell
  python -m src.main --no-cache tests/test_questions.json
  ```

  In `--no-cache` mode, every question is sent directly to the Gemini LLM without generating embeddings (`embedding_api_calls = 0`) and without querying Qdrant.

### Input JSON Format

The experiment runner reads a JSON object containing a `"questions"` array, where each item requires `"id"` and `"question"` fields (see [`tests/test_questions.json`](tests/test_questions.json)):

```json
{
  "questions": [
    {
      "id": "Q01",
      "question": "What is the difference between a primary key and a foreign key in a relational database?"
    }
  ]
}
```

### Experiment Output Files

Each run writes two non-overwriting files to [`results/`](results/):

- `questions_<tag>_<n>.csv`: Per-question log including `question_id`, `cache_status`, `similarity_score`, `matched_question_id`, `best_candidate_id`, `response_time_seconds`, `embedding_called`, `llm_called`, `response`, and `error`.
- `summary_<tag>_<n>.json`: Aggregate run metadata including hit/miss counts, hit/miss rates, embedding and LLM API call counts, total execution time, and average response time.

---

## Testing

Automated tests are written with `pytest`:

```powershell
pytest
```

- **Unit tests** mock external APIs and use temporary/in-memory Qdrant instances, so they run offline without a `GEMINI_API_KEY`.
- **Integration tests** in [`tests/test_embeddings.py`](tests/test_embeddings.py) and [`tests/test_llm.py`](tests/test_llm.py) make live Gemini API calls and are skipped by default unless `RUN_INTEGRATION_TESTS=1` and a valid `GEMINI_API_KEY` are set in `.env` or the environment.

---

## Experimental Results and Analysis

### Experiment Setup

The benchmark dataset ([`tests/test_questions.json`](tests/test_questions.json)) consists of **50 questions** executed sequentially (`Q01–Q50`):

- **20 original questions** (each paired with a later paraphrase)
- **20 paraphrased questions** (6 light, 8 medium, 6 heavy paraphrases)
- **8 hard negative questions** (closely worded questions with different meanings)
- **2 distinct unrelated questions**

The dataset was evaluated at cosine similarity thresholds **`0.80`**, **`0.85`**, **`0.90`**, and **`0.95`**, as well as in **`no_cache`** baseline mode.

### Saved Result Files

- **Per-question CSV logs:** [`results/questions_0.80.csv`](results/questions_0.80.csv), [`results/questions_0.85.csv`](results/questions_0.85.csv), [`results/questions_0.90.csv`](results/questions_0.90.csv), [`results/questions_0.95.csv`](results/questions_0.95.csv), [`results/questions_no_cache.csv`](results/questions_no_cache.csv)
- **Aggregate JSON summaries:** [`results/summary_0.80.json`](results/summary_0.80.json), [`results/summary_0.85.json`](results/summary_0.85.json), [`results/summary_0.90.json`](results/summary_0.90.json), [`results/summary_0.95.json`](results/summary_0.95.json), [`results/summary_no_cache.json`](results/summary_no_cache.json)
- **Detailed analysis notebook (in Serbian):** [`notebooks/semantic_cache_analysis.ipynb`](notebooks/semantic_cache_analysis.ipynb)

### Summary of Measured Results

| Mode / Threshold | Cache Hits | Cache Misses | Hit Rate | Embedding Calls | LLM Calls | Total Time (s) | Avg Time / Query (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_cache` | — | — | — | 0 | 50 | 199.38 | 3.97 |
| `0.80` | 28 | 22 | 56.0% | 50 | 22 | 93.32 | 1.85 |
| `0.85` | 25 | 25 | 50.0% | 50 | 25 | 95.55 | 1.89 |
| `0.90` | 17 | 33 | 34.0% | 50 | 33 | 129.45 | 2.57 |
| `0.95` | 5 | 45 | 10.0% | 50 | 45 | 164.43 | 3.27 |

### Key Findings

- **Latency and LLM call reduction:** Compared to `no_cache` (`199.38 s`, 50 LLM calls), thresholds `0.80` and `0.85` cut total execution time by **53.2%** and **52.1%** and reduced LLM calls by **56%** and **50%**, respectively. At `0.90`, execution time dropped by **35.1%** (33 LLM calls), while `0.95` saved **17.5%** (45 LLM calls).
- **Precision vs. recall trade-off:** Raising the threshold monotonically eliminates false positives (`FP`: `9 → 5 → 2 → 0` across `0.80 → 0.85 → 0.90 → 0.95`), but reduces paraphrase recall above `0.85` (`FN`: `1 → 0 → 5 → 15`). Threshold `0.85` achieved 100% paraphrase recall (`TP = 20`, `FN = 0`) with 5 false positives, whereas `0.95` achieved 100% precision (`FP = 0`) at the cost of missing 15 of 20 paraphrases.
- **Similarity overlap:** As shown in [`notebooks/semantic_cache_analysis.ipynb`](notebooks/semantic_cache_analysis.ipynb), paraphrase scores (minimum `0.8650` on `Q43`) overlap with hard negative scores (maximum `0.9493` on `Q26`), meaning no single cosine similarity threshold can simultaneously achieve 100% recall and zero false positives.

---

## Limitations and Future Improvements

### Current Limitations

- **Embedding API dependency on every query:** Even on a `CACHE HIT`, an API call to `gemini-embedding-2` is required to vectorize the incoming question.
- **Local Qdrant storage:** Qdrant runs in local file mode (`./qdrant_data`), which is suited for single-process usage rather than concurrent multi-service deployments.
- **Single-threshold decision boundary:** Relying solely on cosine similarity cannot separate closely worded hard negatives from heavy paraphrases.
- **In-memory session stats:** Hit/miss counters in [`src/semantic_cache.py`](src/semantic_cache.py) reset between separate CLI invocations.
- **Lazy TTL expiration:** Expired entries are excluded at query time via `expires_at > now` rather than periodically purged from disk.

### Possible Future Improvements

- Use a **local embedding model** to eliminate external API calls on cache hits.
- Add a **two-stage verification step** (e.g., a cross-encoder reranker or lightweight classifier) for borderline similarity scores to filter out hard negatives.
- Support a **client–server Qdrant deployment** for concurrent access and horizontal scaling.
- Add **periodic cleanup** of expired Qdrant points and persistent cache metrics.
