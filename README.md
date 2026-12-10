# Aperture

Aperture is a local, cost-aware retrieval-augmented generation (RAG) router. It chooses how much retrieval work to do for a question and reports the selected pipeline, retrieved evidence, answer source, timings, and generation token counts.

## How it answers

| Pipeline | What it does |
| --- | --- |
| Direct | Sends the question straight to Ollama. |
| Standard | Uses vector similarity in PostgreSQL with pgvector to retrieve passages, then answers using that evidence. |
| Deep | Combines vector and full-text search with reciprocal rank fusion, then uses a cross-encoder to rerank the candidates before answering. |

In **Auto** mode, the rule-based router selects one of these pipelines. For supported Nimbus workspace-capacity questions, Standard and Deep can compute the answer in Python after retrieving both plan passages. The CLI reports the answer source as `python_capacity` or `ollama`.

## Run locally on Windows

Open PowerShell in the project root. You’ll need Python 3.12, Docker Desktop with Compose, and Ollama.

1. Create the virtual environment and install the pinned dependencies.

   ~~~powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ~~~

2. Create the local database password on first setup. The repo ignores `.env`.

   ~~~powershell
   if (-not (Test-Path -LiteralPath .env)) {
       .\.venv\Scripts\python.exe -c "import secrets; from pathlib import Path; Path('.env').open('x').write('POSTGRES_PASSWORD=' + secrets.token_hex(32) + '\n')"
   }
   ~~~

3. Start Docker Desktop, wait for its Linux engine to be ready, then start the database and apply the two SQL scripts in order.

   ~~~powershell
   docker desktop start
   docker compose up -d --wait --wait-timeout 120
   Get-Content -Raw sql/001_document_chunks.sql |
       docker compose exec -T db psql -U aperture -d aperture -v ON_ERROR_STOP=1
   Get-Content -Raw sql/002_keyword_search.sql |
       docker compose exec -T db psql -U aperture -d aperture -v ON_ERROR_STOP=1
   ~~~

4. Start Ollama. If it isn’t responding, run `ollama serve` in a separate PowerShell window and leave it running. Download the configured models, ingest the sample policy, and start the CLI.

   ~~~powershell
   ollama pull all-minilm:22m
   ollama pull qwen2.5:1.5b
   .\.venv\Scripts\python.exe -B ingest.py
   .\.venv\Scripts\python.exe -B main.py
   ~~~

   Choose **auto** and ask **How long does Nimbus Pro retain audit logs?** The sample policy gives **30 days**. Deep also loads its configured cross-encoder on first use, which may require a model download.

## Tests

~~~powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B check_router.py
~~~

These checks run without PostgreSQL or Ollama.

## Routing benchmark

The learned router is an offline experiment. It was trained on 21 questions with a graded outcome for each of the three pipelines. It predicts a reward for each route from the question text. The reward starts at 1 for a correct answer or 0 for a wrong answer and subtracts 0.02 per recorded second, capped at 0.20.

On eight held-out questions covering general topics and the sample Nimbus policy, both routers were scored against the same saved pipeline outcomes.

| Router | Correct | Mean recorded time | Mean reward | Direct / Standard / Deep |
| --- | ---: | ---: | ---: | ---: |
| Rule-based | 6/8 | 4.71 s | 0.656 | 2 / 5 / 1 |
| Learned | 5/8 | 4.99 s | 0.525 | 0 / 2 / 6 |

The learned router chose Deep six times and Direct zero times. It missed the 10-day audit log question that the rules got right. These results apply to this small benchmark and one policy document. The rule-based router remains the default.

### Reproduce the comparison offline

Train the model from the saved training rows, then compare it with the rules using the reviewed final grades. This can run with Docker and Ollama stopped.

~~~powershell
.\.venv\Scripts\python.exe -B train_router.py --data .\learning_data\routing_train_combined.csv --model .\learning_data\router_reproduced.joblib
.\.venv\Scripts\python.exe -B compare_routers.py .\evaluation_results\reviewed\20261210T121833_620674Z.jsonl --model .\learning_data\router_reproduced.joblib
~~~

The first command shows a leave-one-question-out comparison on the training questions before fitting the saved model on all 21. The second command scores the final eight questions. For a new live evaluation, pass a case file to `evaluate.py` with `--cases` and add `--include-auto` to include the rule-based Auto mode alongside the three fixed pipelines.

### Contextual bandit experiment

The offline epsilon-greedy simulator uses the rule-based router's suggestion as its context. On each round, it chooses a pipeline and updates its estimate using the saved reward for that choice. After training, its frozen policy keeps Direct and Standard and sends Deep questions to Standard.

Both routers were scored on the same [reviewed pipeline outcomes](evaluation_results/reviewed/20261210T130718_524392Z.jsonl) for eight fresh questions.

| Router | Correct | Mean recorded time | Mean reward |
| --- | ---: | ---: | ---: |
| Rule-based | 5/8 | 4.84 s | 0.528 |
| Contextual bandit | 5/8 | 5.02 s | 0.525 |

On the six questions where the routes differed, Deep averaged 4.92 seconds and Standard averaged 5.15 seconds. Standard finished faster on zero of those six questions. The scores use the saved grades, which required fraction notation for the workspace-limit ratio question. The rule-based router remains the default.

Recreate the frozen policy and score it against the reviewed results offline.

~~~powershell
.\.venv\Scripts\python.exe -B simulate_bandit.py
.\.venv\Scripts\python.exe -B compare_routers.py .\evaluation_results\reviewed\20261210T130718_524392Z.jsonl --cases .\routing_bandit_test.json --bandit-policy .\learning_data\bandit_policy.json
~~~
