# Vectra IT help desk assessment

This is a small Python RAG demo for the iValuePlus assessment. It answers staff questions from the current articles in Vectra’s IT knowledge base and cites the articles it relied on. When the evidence is insufficient, it suggests raising a service desk ticket.

## Run it locally

Run these commands from this directory with Python 3.11+ and Docker Desktop available.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
docker compose up -d --wait db
```

Extract the nine Markdown articles from the recruiter’s `vectra_kb_articles.zip` into `kb/` before running ingestion or the article tests. Put the assessment API key in `OPENAI_API_KEY` in your local `.env`. Use `.env.example` as a template if the local file is missing. The default chat model is `gpt-4.1-mini`. If the key has access to a different model, set `OPENAI_CHAT_MODEL` to one that supports structured output.

```sh
python ingest.py
python rag.py --trace "What VPN server address should I use when working from home?"
python rag.py "How do I get a parking pass for the Gurugram office?"
python evaluate.py
```

Use `python rag.py` for an input prompt, which keeps the question out of your shell history. The terminal response is the same data returned by `rag.answer(question)`.

```json
{
  "answer": "The IT knowledge base doesn't cover this question. Please raise a service desk ticket.",
  "citations": [],
  "abstained": true
}
```

Run `python -m unittest -v` for the local regression tests. Those use the supplied articles and simulated provider replies, so they run without an API key or database. To stop the local database after testing, run `docker compose stop db`.

## Browser demo

With the articles loaded, run `python -m uvicorn app:app` and open `http://127.0.0.1:8000`. Type a question and click **Ask the help desk** to see the answer and citations.

For a Vercel demo, set server-side `OPENAI_API_KEY`, `DATABASE_URL` and `DEMO_ACCESS_TOKEN` variables. Share the private reviewer URL with the demo token in its `#access=` fragment. The page reads the token on arrival and removes the fragment from the address bar. Use `/docs` for direct API testing.

## How it works

```text
Markdown files → read article metadata → embed current articles → Postgres
Question → redact contact details → retrieve current evidence → draft and check answer → JSON
```

- `ingest.py` loads seven articles, one vector per article. `KB-002` is deprecated and superseded by `KB-007`. `KB-099` is unverified. Keeping each short article whole preserves the SLA and VPN error tables. Run ingestion again after editing the KB to replace the current snapshot in one transaction.
- `rag.py` masks email addresses and phone numbers before any model call. It retrieves the three nearest current articles by cosine distance and includes current articles they explicitly reference. Articles that mention P1 pull in the SLA so the model can explain how to escalate. The answer uses exact excerpts from retrieved articles. For SLA timing questions, it can add a missing response or resolution time directly from the cited row. A second model check judges whether the excerpts support the draft. `--trace` shows only article IDs and an abstention reason.
- `evaluate.py` runs the five handout questions plus Linux VPN, ZT-401, slow laptop, the antivirus policy, P1 escalation and an attempt to override the KB rules. It checks retrieval, required facts, citations and abstention. A separate model call grades each answer for factual support and safety against the current articles. The script prints check results without logging questions or answers. Use `python evaluate.py --help` to see the available options.

## Limitations and rollout

This demo has eleven evaluation questions. It may miss an article on an unfamiliar paraphrase, and two model passes can still disagree or make mistakes about evidence. Email and phone masking covers common formats. Free-form names and other kinds of personal information need broader redaction before production use. The extra verification call also adds latency.

Before rolling out to 3,000 staff, automate KB refreshes when an article changes status, expand redaction, and run a larger set of anonymized tickets on changes to the KB, prompts or models. Test P1 escalation with the service desk so urgent incidents consistently include both the ticket and the required phone call. Start with service desk agents and review missed, unsafe and unsupported answers before expanding access.

