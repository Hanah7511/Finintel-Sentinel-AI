# FinIntel Sentinel AI

> A multi-agent AML investigation system. It takes an alert from a detection engine, investigates it with AI agents that check the transaction records, the money trail and the law, and drafts a Suspicious Activity Report (SAR). **A human analyst always makes the final decision.** Every agent step is checked by a separate guardrails gateway.

![Status](https://img.shields.io/badge/Status-In%20Progress-orange)
![Python](https://img.shields.io/badge/Python-3.10-blue)
![LangGraph](https://img.shields.io/badge/Agents-LangGraph-purple)
![MCP](https://img.shields.io/badge/Guardrails-MCP-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## Contents

1. [Where FinIntel fits](#where-finintel-fits)
2. [The problem it solves](#the-problem-it-solves)
3. [Status at a glance](#status-at-a-glance)
4. [Architecture](#architecture)
5. [Hybrid retrieval: vector, graph and SQL](#hybrid-retrieval-vector-graph-and-sql)
6. [The three agents](#the-three-agents)
7. [How FinGuard checks every step](#how-finguard-checks-every-step)
8. [Running the LLM reliably](#running-the-llm-reliably)
9. [The SAR draft](#the-sar-draft)
10. [Built: law retrieval](#built-law-retrieval)
11. [Built: Investigation agent](#built-investigation-agent)
12. [Built: Compliance agent](#built-compliance-agent)
13. [Security and data handling](#security-and-data-handling)
14. [Getting started](#getting-started)
15. [Project structure](#project-structure)
16. [Tech stack](#tech-stack)
17. [Roadmap](#roadmap)
18. [Known limits](#known-limits)

---

## Where FinIntel fits

FinIntel is one of three systems in the **Financial Risk Intelligence Platform**:

| System | Job | Repo |
|---|---|---|
| **FinRisk** | Detection: rules, statistics, machine learning and graph analysis score each transaction and raise alerts | [Finrisk-Intelligence-Platform](https://github.com/Hanah7511/Finrisk-Intelligence-Platform) |
| **FinIntel** (this repo) | Investigation: AI agents investigate an alert and draft a SAR for a human analyst | this repo |
| **FinGuard** | Guardrails: checks every agent step (permissions, personal data masking, sanctions, grounding of legal claims, final check) | [Finguard-LLM-Guardrails-Gateway](https://github.com/Hanah7511/Finguard-LLM-Guardrails-Gateway) |

```
FinRisk  ──alert──►  FinIntel agents  ──SAR draft──►  human analyst decides
                          │
                every step checked by FinGuard (over MCP)
```

The three systems stay separate. FinIntel never imports FinRisk's or FinGuard's code: it reads FinRisk's database and talks to FinGuard over the Model Context Protocol (MCP), the same way any agent would.

---

## The problem it solves

When a detection system raises an alert, an analyst has to do the same legwork every time: pull up the transaction, look at the customer's history, follow the money to see who else is involved, screen the people against sanctions lists, find which law applies, and write it all up as a SAR. Most of that time goes on gathering and writing, not on judgement.

FinIntel automates the gathering and the first draft, so the analyst can spend their time on the decision. It is designed for a regulated setting, so:

- **every agent step is checked** by FinGuard before it runs or before its result is used;
- **personal data is masked** before any AI model sees it;
- **every legal claim must cite the law**, and is checked against that law's text;
- **nothing is filed automatically**: FinIntel only drafts, and a person decides.

---

## Status at a glance

| Part | Status |
|---|---|
| Law retrieval: chunking, embeddings, ChromaDB, search with citations (US, UAE, FATF) | ✅ Built |
| Hybrid law search: meaning (vectors) and keywords (BM25), joined by rank fusion; right law in the top 3 for 97% of eval questions | ✅ Built |
| Minimum similarity: law too far in meaning is never returned; no law left means the alert goes to an analyst | ✅ Built |
| FinGuard client: starts FinGuard's MCP server, signs every call with the agent's key | ✅ Built |
| SQL tool: look up one payment in FinRisk's SQL Server | ✅ Built |
| Investigation agent (LangGraph, fixed steps, every step through FinGuard) | ✅ Built |
| Compliance agent: sanctions screening of every party (by token), law search for the alert's pattern | ✅ Built |
| Law-search cache: the same law question is answered from disk; cleared when the index is rebuilt | ✅ Built |
| One command runs both agents on an alert through one FinGuard process | ✅ Built |
| Step timer: time per agent step, with FinGuard's share, printed after every run | ✅ Built |
| Data source layer: the agents read transactions through one small layer, chosen by `DATA_SOURCE` (FinRisk now; IBM's labelled data next) | ✅ Built |
| Law retrieval eval: 33 questions with expected citations, scored by topic, fails if a passing question breaks | ✅ Built |
| Tests: 104, with a fake FinGuard, a fake law search and an in-memory database | ✅ Built |
| Summarization agent: SAR draft written by an LLM, checked by FinGuard | 🟡 Next |
| Reliable LLM calls: retry with backoff, safe fallback, confidence score, cost and tokens per alert | ⬜ Planned (with the Summarization agent) |
| Money trail: who a customer paid and was paid by, circles in date order, many-into-one (NetworkX) | ✅ Built |
| Customer history tool, and an LLM that chooses the Investigation agent's tools | ⬜ Planned |
| Alerts exported by FinRisk, end-to-end run, evaluation, API and Docker | ⬜ Planned |

---

## Architecture

The full design. Green boxes are built, yellow is next, grey is planned.

```mermaid
flowchart TD
    A["FinRisk alert<br/>risk score, severity, signals"] --> I

    subgraph FI["FinIntel (LangGraph)"]
        I["Investigation agent<br/>what happened, who is involved"]
        C["Compliance agent<br/>sanctions, which law applies"]
        S["Summarization agent<br/>writes the SAR draft (LLM)"]
        I --> C --> S
    end

    subgraph TOOLS["Tools and knowledge"]
        T1["SQL tool<br/>transaction_lookup"]
        T2["SQL tool<br/>customer_history"]
        T3["Graph tool<br/>money trail"]
        T4["Hybrid RAG<br/>law search"]
    end

    I --> T1
    I --> T2
    I --> T3
    C --> T4

    T1 --> DB[("FinRisk<br/>SQL Server")]
    T2 --> DB
    T3 --> G[("FinRisk<br/>transaction graph")]
    T4 --> V[("ChromaDB<br/>US, UAE, FATF law")]

    FG{{"FinGuard gateway (MCP)<br/>risk triage · tool permission · PII masking<br/>sanctions · grounding · final check"}}
    I -.every step.-> FG
    C -.every step.-> FG
    S -.every step.-> FG

    S --> R["SAR draft"] --> H["Human analyst<br/>decides and files"]

    classDef built fill:#d4edda,stroke:#28a745,color:#000
    classDef next fill:#fff3cd,stroke:#ffc107,color:#000
    classDef planned fill:#e9ecef,stroke:#6c757d,color:#000
    class I,C,T1,T3,T4,DB,G,V,FG built
    class S next
    class T2,R planned
```

### How an alert moves through the system

1. **FinRisk raises an alert** with its risk score, severity and signals (structuring flag, velocity, amount, country...).
2. **Investigation agent** works out what happened: it looks up the transaction and follows the money trail (the customer's history is planned). Every result is masked by FinGuard before the agent keeps it.
3. **Compliance agent** screens every person and company against sanctions lists (by the token FinGuard gave them, never by name), and searches the law for the rules that match the pattern (for example structuring, or the cash reporting rule).
4. **Summarization agent** writes the SAR draft. FinGuard checks each legal claim against the law it cites, and runs a final check on the whole report.
5. **A human analyst** reads the draft, sees the real values that FinGuard masked (only an analyst can unmask them), and decides whether to file.

If FinGuard says no at any step, the AI stops: the agents never carry on after a refusal. **But the alert is never dropped:** the run ends as `needs_analyst_review` with the reason and FinGuard's request id, so the analyst can find FinGuard's audit record for that decision. Unsafe text is kept away from the AI; only the reason travels with the case.

---

## Hybrid retrieval: vector, graph and SQL

An investigation needs three different kinds of information. Each one is fetched in the way that fits its shape:

| Information | Example question | How FinIntel gets it | Why this method | Status |
|---|---|---|---|---|
| **The law** (text) | "When must a bank file a SAR?" | **Hybrid RAG**: search the law by meaning and by keywords; every answer carries its citation | Law is text. Meaning finds the rule when the question uses different words; keywords find it when the question uses the law's exact terms | ✅ Built |
| **The records** (rows) | "How much was paid, when, from where? How old is the account?" | **SQL tool**: a fixed, read-only query to FinRisk's SQL Server | Records are exact values. A query returns them exactly; nothing is guessed | ✅ Started (one payment by id) |
| **The money trail** (connections) | "Who did this account send money to? Is any of them two steps from a sanctioned party? Does money go round in a circle?" | **Graph tool**: query FinRisk's transaction graph directly (accounts as nodes, payments as edges) | Laundering hides in the connections between accounts. A graph answers multi-step questions that rows and text cannot | ✅ Built (NetworkX) |

**Why not Graph RAG over the law?** In AML, the important relationships are in the *transaction data*, not in the law text. Querying the transaction graph directly gives exact links that an auditor can check, instead of links an LLM pulled out of text. The law corpus is small and already organised by citation, so text search (meaning plus keywords) is enough for it. This was a deliberate design decision: graph where the connections are, vectors where the meaning is.

---

## The three agents

| | Investigation agent | Compliance agent | Summarization agent |
|---|---|---|---|
| **Job** | What happened, and who is involved | Are any parties sanctioned; which law applies | Write the SAR draft |
| **Tools** | `transaction_lookup` ✅, `money_trail` ✅, `customer_history` | `sanctions_check` (FinGuard), `rag_retrieval` (law search ✅) | `report_template` |
| **FinGuard checks** | risk triage, tool permission, personal data masking, hidden instructions in results | sanctions screening, tool permission, hidden instructions in the law text | grounding of every legal claim, final check |
| **LLM?** | Not yet: one tool, nothing to choose. An LLM is added once it has several tools to choose between | No: fixed steps | Yes: writing the draft is language work |
| **Status** | ✅ Built (fixed steps) | ✅ Built (fixed steps) | 🟡 Next |

Each agent has **its own secret key** and **its own list of allowed tools** in FinGuard's policy. An agent cannot call another agent's tools, and cannot pretend to be another agent.

---

## How FinGuard checks every step

This is the built Investigation agent's run, step by step:

```mermaid
sequenceDiagram
    participant A as Investigation agent
    participant FG as FinGuard (MCP)
    participant DB as FinRisk SQL Server

    A->>FG: finguard_assess_risk(alert)
    FG-->>A: LOW / MEDIUM / HIGH (block = stop)
    A->>FG: finguard_validate_tool_call(transaction_lookup, TXN-1)
    FG-->>A: approved? (key, allowlist, parameter format)
    A->>DB: SELECT one payment (read-only)
    DB-->>A: raw row
    A->>FG: finguard_pii_and_compliance_check(raw text)
    FG-->>A: masked text, safe_to_use
    Note over A: keeps only the masked text
```

FinGuard is a separate project with its own tests and measurements. See its [README](https://github.com/Hanah7511/Finguard-LLM-Guardrails-Gateway) and [SECURITY.md](https://github.com/Hanah7511/Finguard-LLM-Guardrails-Gateway/blob/main/SECURITY.md) for what each check does and how well it works.

---

## Running the LLM reliably

*(The law-search cache is built; the rest comes with the Summarization agent, the first agent with an LLM.)* An LLM in production fails in ordinary ways: the service is busy, a call times out, an answer is weak, the bill grows unnoticed. FinIntel handles each one:

| Need | How FinIntel will handle it | Why |
|---|---|---|
| **Retry with backoff** | When the LLM service times out or says "too many requests", wait and try again: 1 s, then 2 s, then 4 s, then stop | Short outages pass on their own; waiting longer each time avoids hammering a busy service |
| **Safe fallback** | If every try fails, the alert is marked "needs analyst review" with what was gathered so far. No half-written draft is ever passed on | A missing draft is safe; a wrong one is not |
| **Confidence score** | Each SAR draft is scored from FinGuard's checks: how many legal claims were supported by the law they cite. A low score is flagged to the analyst | The analyst sees at a glance which drafts need the closest reading |
| **Cost and tokens per alert** | Every LLM call records its tokens, cost and time; the totals are kept per alert, for example "this alert: 2,100 tokens, $0.003, 4 s" | Shows what an investigation really costs, and catches a prompt that suddenly grows |
| **Law-search cache** ✅ | The same law question gets the stored answer instead of a new search; the cache is cleared when the law index is rebuilt | The law does not change between runs, so searching again only wastes time. A cache hit also skips loading the search model |

**Why the law cache is safe:** the law questions come from fixed templates chosen by the alert's pattern (every alert asks the SAR rule; a structuring alert also asks the structuring rule; a cash payment also asks the cash reporting rule). A question never contains a name, an amount or a case id, so two structuring alerts share the same cached law and nothing about either case is stored.

**What is deliberately *not* cached:**
- **LLM answers and SAR drafts.** Two alerts with the same pattern still have different customers, amounts and dates. A cached draft would put the wrong facts in a SAR, and could carry one customer's details into another customer's case. In AML that is a data leak, and every case must be investigated on its own facts.
- **Transaction and money-trail lookups.** They are database queries, so they cost no LLM tokens, and new payments arrive all the time, so a stored answer could miss the newest ones.

The real cost in FinIntel will be the LLM calls. For those, the plan is the LLM provider's own prompt caching, which reuses the fixed part of the prompt (instructions and law text) at a lower price, never the answer.

FinGuard already has its own versions of some of these for its checks (cost per call, a confidence gate, a time limit and a fail-safe "needs review" answer). FinIntel adds them at the level of a whole investigation.

---

## The SAR draft

*(Planned.)* The draft follows the questions a SAR has to answer:

| Section | Filled by | Example |
|---|---|---|
| Who | Investigation (SQL tool) | Customer and linked accounts, masked by FinGuard |
| What | Investigation | Six cash deposits of $9,500 |
| When | Investigation | Dates of the activity |
| Where | Investigation (graph tool) | Counterparties, countries |
| Why suspicious | Compliance (law search) | "Matches structuring, 31 CFR 1010.100(xx)", with citation |
| How | Summarization | The pattern, for example money fanned out, then came back in a cycle |
| Evidence | All | Transaction ids, FinRisk score and top contributing layer |
| Recommendation | Summarization | File or close, for the analyst to decide |

The SAR rule for banks (31 CFR 1020.320) is itself in the law index.

---

## Built: law retrieval

```
US federal AML law (public domain, in the repo)              data/knowledge_base/us_aml_regulations.json
+ UAE law and FATF Recommendations (local only, if present)  data/knowledge_base/aml_regulations_local.json
      ↓ chunk   ~1,000 characters, 200 overlap, cut at sentence ends, citation kept on every chunk
      ↓ embed   sentence-transformers/all-MiniLM-L6-v2 (runs locally, 384 numbers per chunk, normalised)
      ↓ store   ChromaDB on disk (cosine similarity), telemetry off
      ↓ query   question → ranked by meaning (vectors) and by keywords (BM25) → fused (RRF)
                → top 3 law sections (best chunk of each) with jurisdiction, citation, similarity and source link
```

| Source | Jurisdiction | Sections | In the repo? |
|---|---|---|---|
| US federal law (31 U.S.C. 5324; 31 CFR 1010.100, .230, .311, .313, .314, .410; 1020.320): cash reporting, aggregation, structuring, beneficial ownership, record keeping, the bank SAR rule | US | 34 | Yes: public domain |
| Federal Decree-Law No. 10 of 2025 (official English translation) and CBUAE Guidance on Transaction Monitoring and Sanctions Screening | UAE | 69 | No: kept local until the terms of use are confirmed |
| FATF Recommendations (R.1, 6, 10, 11, 12, 16, 19, 20, 24) | International | 9 | No: copyrighted |

All 112 sections become 293 chunks (US law only: 34 sections, 74 chunks). Each entry records its source URL and retrieval date. `--in US | UAE | International` limits a search to one jurisdiction.

A long section is split into several chunks, and two chunks of the same section often both score high. The search therefore keeps only the best chunk of each section, so the top 3 are always three different laws.

**Hybrid search: meaning plus keywords.** Every chunk is ranked twice:
- **by meaning** (vector similarity): finds the law when the question uses other words ("sued" and "liability");
- **by keywords** (BM25, over the section title and text): finds the law when the question uses its exact, rare terms ("beneficial ownership", "proceeds"). Rare words count more than common ones like "bank".

The two rankings are joined by **Reciprocal Rank Fusion**: a chunk gets 1/(60 + its place) from each list, so a law near the top of either list can reach the top 3. Places are compared, not scores, because the two searches score on different scales. BM25 is a few lines of code (`src/vector_store/keyword_search.py`), not a library: the index has only 293 chunks, so both searches look at every chunk. The `similarity` shown with each result is still the meaning similarity.

The law-search cache stamps every answer with the search version, so answers from the older search are never reused.

**Examples:**
- "When must a bank file a suspicious activity report?" returns 31 CFR 1020.320(a), (b) and (e).
- "Customer splits cash deposits to avoid the 10000 dollar report" returns the aggregation rule, the structuring offence (31 U.S.C. 5324(a)) and the cash reporting rule, though the question never says "structuring".
- With `--in UAE`, "When must suspicious transactions be reported to the FIU?" returns the CBUAE guidance on filing with the UAE Financial Intelligence Unit.
- "Politically exposed persons enhanced due diligence" returns FATF Recommendation 12.

**What kind of RAG this is:** advanced RAG over the law, without the generation step yet. Under the base search it has hybrid search (vectors plus keywords), a jurisdiction filter, one chunk per section, a cache, FinGuard's scan of the retrieved text and a regression eval. It is not Graph RAG (the law stays text search by design) and not yet agentic RAG (the agents' law questions come from fixed templates, not from an LLM).

### Measured: the retrieval eval

Examples show the search *can* work; an eval shows *how often* it does. `evals/retrieval_eval_set.json` holds 33 questions written the way an analyst would ask them, each with the law section(s) that answer it. The expected citations were written from the law text before the search was run, so the search is not graded against itself.

| Topic | Questions | hit@1 | hit@3 | MRR | hit@3 before (vectors only) |
|---|---|---|---|---|---|
| SAR rule | 7 | 1.00 | 1.00 | 1.00 | 0.86 |
| Cash reports | 2 | 0.50 | 1.00 | 0.75 | 1.00 |
| Structuring | 4 | 0.00 | 1.00 | 0.46 | 1.00 |
| Beneficial ownership | 4 | 0.50 | 1.00 | 0.75 | 0.75 |
| Record keeping | 2 | 1.00 | 1.00 | 1.00 | 1.00 |
| UAE law and guidance | 9 | 0.44 | 0.89 | 0.61 | 0.78 |
| FATF | 5 | 1.00 | 1.00 | 1.00 | 1.00 |
| **All** | **33** | **0.64** | **0.97** | **0.78** | **0.88** |

*hit@3: the right law is in the top 3 results, which is what the agents use. hit@1: it is first. MRR: 1 if first, ½ if second, ⅓ if third, 0 if missing.*

**How it is used:** after any change to chunking, the embedding model, the number of results or the index, the eval is run again. It compares the run with the saved baseline (`evals/retrieval_baseline.json`) and **fails if any question that passed before now fails**. It searches the index directly, never through the cache, which would hide a change.

**What it has already shown:**
- **One chunk per section** made every result list three different laws, but did not raise the score: the missed laws were further down than 4th place. Without the eval, the fix would have looked like it solved the misses.
- **Vectors alone missed 4 questions**, all because the question's words differ from the law's: "protected from being sued" against "limitation on liability", and "suspects proceeds of crime" matching the UAE definitions article rather than the reporting article (Article 18).
- **Hybrid search found 3 of the 4: hit@3 went from 0.88 to 0.97**, with no question lost. It was chosen by an experiment on this eval: keywords alone scored 0.76 (worse than vectors), vectors plus keywords 0.91, and adding the section title and word forms ("reported", "reports") 0.97. In CI, with US law only, it finds all 19 US questions.
- **The trade-off: hit@1 fell from 0.67 to 0.64.** The right law is in the top 3 more often, but first slightly less often (structuring questions now find it 2nd or 3rd). The agents use all three results, so hit@3 is the number that matters for them.
- **Be careful with the 0.97.** The settings were picked on these same 33 questions, so the score is likely a little optimistic. New questions, written without looking at the results, would give a fairer number.
- **1 question is still missed** (uae-07, sanctions name screening): the search returns neighbouring sections of the same CBUAE guidance (3.2, 3.4.2, 3.5) instead of 3.4.1.
- **Search always returned something.** A meaningless question still got three results; with keywords added, "What is the weather like in Dubai?" even got a law at similarity −0.10 into its top 3, because of one shared word. Fixed by the minimum similarity below.

### Minimum similarity: "no relevant law" is an answer

A law chunk less similar in meaning than **0.30** is never returned, even if keywords ranked it high. Fewer than 3 results, or none, means nothing else is close enough. If the Compliance agent ends up with no law at all, the alert goes to an analyst: a SAR draft must not be written without law to cite.

**How 0.30 was chosen:** by measuring, on two sets of questions.

| | Lowest / highest similarity | Result at 0.30 |
|---|---|---|
| The 33 eval questions (have an answer) | the right law always scored **0.337 or more** | all kept, hit@3 still 0.97 |
| 15 questions this law cannot answer (`evals/no_answer_set.json`) | 10 of them scored **below 0.30** on every chunk | **10 of 15 get nothing**: all 6 off-topic, 4 of 9 near-topic |

0.30 sits below every right answer, with a small margin, so no right law is thrown away. A higher value would catch more of the unanswerable questions, but would start dropping right answers (the lowest is 0.337).

**What it cannot do:** 5 near-topic questions still get law (GDPR, insider trading, Basel III, credit card fees, ATM complaints; best similarities 0.35 to 0.59). To this model they look like banking law, close enough to AML law in meaning. A similarity threshold cannot separate them; that is the job of FinGuard's grounding check, which rejects any legal claim the cited law does not support. The agents' own law questions are fixed AML questions and score 0.40 or more, so they are not affected.

The eval now runs both sets, and **fails if an unanswerable question that got nothing in the baseline gets law now**. That protects the threshold from being loosened by accident.

---

## Data sources: the agents do not care where the data comes from

The agents read transactions through one small layer (`src/data_sources/`). A source is three things: a `lookup` for one payment, a `trail` for the money around one account, and a file of alerts. Everything else (the agents, FinGuard's checks, the law search, the SAR draft) is the same for every source. `DATA_SOURCE` in `.env` chooses:

| Source | Data | Good for | Status |
|---|---|---|---|
| `finrisk` (default) | FinRisk's payments table in SQL Server | Showing the three systems working together | ✅ Built (the same code as before, moved behind the layer) |
| `ibm` | IBM's AML transactions, with 370 laundering cases labelled by pattern | **Measuring accuracy**: the right answer is known | 🟡 Data loaded and lookup built; money trail and pattern naming next |

**Why a layer:** FinRisk's table has no planted laundering, so FinIntel's accuracy cannot be measured on it. IBM's data can measure it, and FinRisk can plug in later as the live source, with no change to the agents.

**IBM's data in FinIntel** (`src/data_sources/ibm_store.py`): IBM's "Transactions for Anti Money Laundering", HI-Small (Altman et al., 2023, data licence CDLA-Sharing-1.0), read from the folder FinRisk keeps it in and loaded once into a DuckDB file outside OneDrive. The data is never committed.

| | |
|---|---|
| Transactions | 5,078,345, between 515,088 accounts, in 15 currencies (amounts keep their own currency: no exchange rates are invented) |
| Laundering cases | 370, each with its pattern: cycle 54, gather-scatter 51, bipartite 49, fan-out 48, scatter-gather 44, stack 43, random 41, fan-in 40 |
| Case transactions found in the main file | 3,209 of 3,209, each on exactly one line |
| Laundering transactions in no labelled case | 1,968 of 5,177: labelled laundering, but IBM gives no pattern for them. The false-alarm test must not count their accounts as normal |
| Load | 134 s once; a 292 MB file. One payment is found in about 10 ms, all payments of one account in under 100 ms |

Each IBM transaction becomes `TXN-<its line in the file>` and each bank + account becomes `CUST-<n>`, the shapes FinGuard's policy already checks, so FinGuard needs no change. The answers (which transactions are laundering, and each case's pattern) are kept in their own tables, which the agents' tools never read; a test checks that a lookup never shows them.

**Rules every source keeps**, because FinGuard's policy and the agent rely on them: ids are `TXN-<digits>` and `CUST-<digits>` (FinGuard checks these exact shapes), the lookup has a `customer_id:` line, "not found" is a normal answer, and no source ever shows the labels its data is graded on. FinGuard's tool names (`transaction_lookup`, `money_trail`) stay the same for every source, so FinGuard's policy does not change.

---

## Built: Investigation agent

One alert in; masked facts about the payment and its money trail out.

```
alert (data/alerts/sample_alerts.json)
   ↓ 1. finguard_assess_risk               FinGuard scores the alert       "block"     → stop
   ↓ 2. finguard_validate_tool_call        may I run transaction_lookup?   refused     → stop
   ↓ 3. transaction_lookup                 one payment from FinRisk's SQL Server
   ↓    finguard_pii_and_compliance_check  mask personal data, look for    not safe    → stop
   ↓                                       hidden instructions
   ↓ 4. finguard_validate_tool_call        may I run money_trail for       refused     → stop
   ↓                                       this payment's customer?
   ↓ 5. money_trail                        the customer's payments graph
   ↓    finguard_pii_and_compliance_check  mask and check, as in step 3    not safe    → stop
masked facts and masked money trail, ready for the next agent
```

The customer id for step 4 is read from the payment found in step 3, so the trail always belongs to the alert's own payment.

A real run against FinRisk's database and FinGuard:

```
ALT-2026-901 (CASE-2026-901, TXN-1)
  [investigation_agent] assess_risk -> LOW (0.18), recommendation=proceed
  [investigation_agent] validate_tool_call transaction_lookup -> approved=True (within_allowlist)
  [investigation_agent] pii_and_compliance_check -> masked [], safe_to_use=True
outcome: facts_ready
facts (masked by FinGuard):
TXN-1:
  customer_id: 1
  payment_timestamp: 2026-04-05 03:45:12.257000
  amount_usd_equivalent: 4329.12
  payment_method: CARD
  transaction_direction: INBOUND
  counterparty_country: Singapore
  customer_avg_amount_30d: 3538.18
  transaction_frequency_24h: 5
  structuring_flag: 0
  velocity_score: 0.2
  new_device_flag: 1
```

**Why there is no LLM in it yet:** in an agent, the LLM's job is to choose which tool to call. This agent always needs the same two tools in the same order, so there is nothing to choose yet. Building it as fixed steps first proved the connections (FinIntel → FinGuard → SQL Server → masked result) without an LLM's cost and risks. The graph is built with LangGraph so an LLM can be added later without a rewrite.

The agent also sends the alert's party names to `finguard_assess_risk` and keeps only the tokens FinGuard returns (for example `[ORGANIZATION_1]`), so the next agent can screen a party without ever seeing its name.

### The money trail

`src/tools/money_trail.py` reads the payment links from FinRisk's table (read-only, never the label columns) and builds a graph in memory with NetworkX: every account is a point, every payment an arrow from payer to payee, following `transaction_direction`. The whole table (64,000 payments) takes about 3 seconds, so it is built once per run. For one customer it reports:

| Section | What it shows |
|---|---|
| Sent to / received from | Every account, with total amount, number of payments, dates and payment ids |
| Next step | Where the accounts it paid sent money next. Only the bank's own customers' payments are in the data, so money paid to an outside account cannot be followed, and the output says so |
| Money coming back round | Circles of up to 4 payments that return to the customer, **only if the payments are in date order** |
| Many into one | Accounts with more senders than 99% of the accounts that receive money (more than 17 in this data) |

From the live run, with FinGuard's masking:

```
[investigation_agent] validate_tool_call money_trail -> approved=True (within_allowlist)
[investigation_agent] money_trail + pii_and_compliance_check -> masked ['US_BANK_NUMBER'], safe_to_use=True

CUST-1 money trail
sent to: 32 account(s), 32 payment(s), $4,043,215.80
  CUST-1 -> ACCT-[US_BANK_NUMBER_1]: $2,233,061.00 in 1 payment(s), 2026-07-02 [TXN-36973]
  ...
received from: 16 account(s), 16 payment(s), $112,290.66
  ACCT-[US_BANK_NUMBER_9] -> CUST-1: $4,329.12 in 1 payment(s), 2026-04-05 [TXN-1]
  ...
money coming back round, payments in date order (up to 4 payments): none
```

FinGuard masks the outside account numbers as per-case tokens, so the same account keeps the same token throughout the case, and only an analyst can unmask it. A customer with a circle (CUST-52) shows:

```
CUST-52 -> CUST-1050 -> CUST-1241 -> CUST-52 [TXN-41575 2027-01-07, TXN-48366 2027-07-08, TXN-6876 2027-07-31]
```

**Why the date order matters:** a circle of accounts is only money going round if each payment comes after the one before. Run for every customer, the tool finds 584 circles (a circle counted once for each customer in it). In 536 of them the payments are in the wrong order, so without the check about 9 in 10 reported circles would have been false. With it, 48 remain.

**Facts, not accusations:** FinRisk's own permutation test found no ring signal in this table, so these circles may well be chance. The tool reports what the payments show, with payment ids as evidence; whether it is suspicious is decided by FinRisk's score and the analyst.

**How it differs from FinRisk's graph layer:** FinRisk uses graph methods to *detect*: it scores payments and raises alerts. The money trail is for *investigating* one alert: it lists the exact accounts, payments and dates a SAR needs. It is a graph tool over transaction data, not Graph RAG.

**Why NetworkX and not Neo4j:** 64,000 payments fit in memory and build in seconds, with no database server to run (in CI or for anyone who clones the repo). FinRisk's graph code uses NetworkX too. A graph database would replace only `load_graph()`; the agent, FinGuard's checks and the tests would not change.

---

## Built: Compliance agent

The Investigation agent's facts and party tokens in; sanctions results and the law that applies out.

```
alert + party tokens from the Investigation agent
   ↓ 1. finguard_sanctions_screen     every party, by token              "block_and_escalate" → stop, a person takes the case
   ↓                                                                     "escalate_for_review" → flagged, work goes on
   ↓ 2. finguard_validate_tool_call   may I run rag_retrieval with       refused              → stop
   ↓                                  these questions?
   ↓ 3. law search (cached)           fixed questions for the alert's pattern
   ↓    finguard_scan_documents       drop any law text with hidden instructions
   ↓    no law left (none close enough, or all flagged)  →  hand to an analyst
sanctions results + the law that applies, with citations
```

`src/run_alert.py` runs both agents on one alert. One FinGuard process serves both, and each agent signs its calls with its own key. A real run, the second time the alert is run:

```
ALT-2026-901 (CASE-2026-901, TXN-1)
  [investigation_agent] assess_risk -> LOW (0.18), recommendation=proceed
  [investigation_agent] validate_tool_call transaction_lookup -> approved=True (within_allowlist)
  [investigation_agent] pii_and_compliance_check -> masked [], safe_to_use=True
  [investigation_agent] outcome: facts_ready
  [compliance_agent] sanctions_screen [ORGANIZATION_1] -> clear (country risk STANDARD)
  [compliance_agent] validate_tool_call rag_retrieval -> approved=True (within_allowlist)
  [compliance_agent] law search -> 3 sections, scan_documents flagged []
  [compliance_agent] outcome: law_ready

law that applies:
  [US] 31 CFR 1020.320(a)  Reports by banks of suspicious transactions  (similarity 0.704)
  [US] 31 CFR 1020.320(b)  Reports by banks of suspicious transactions  (similarity 0.6)
  [US] 31 CFR 1020.320(e)  Reports by banks of suspicious transactions  (similarity 0.586)

law-search cache: 1 hits, 0 misses
```

The first run showed `0 hits, 1 misses`. The second was answered from the cache, so the search model was not loaded at all.

**Why no LLM here either:** which law applies follows from the alert's pattern, and sanctions screening is a fixed check. Fixed steps give the same answer every time and cost nothing; an LLM would add cost and the risk of a made-up citation.

---

## Security and data handling

| Rule | How it is done |
|---|---|
| **FinGuard stays separate** | FinIntel starts FinGuard's MCP server as its own program, with FinGuard's own Python and settings, and passes it none of FinIntel's secrets |
| **Agents never handle their keys** | The FinGuard client adds the agent's name and key to each call in code. The key is never in a prompt or a tool parameter, and is hidden when the session is printed |
| **Raw data is never kept** | A tool result is masked by FinGuard in the same step it is read. Only the masked text enters the agent's state |
| **The database is read-only** | One fixed query with the id passed as a parameter, so it cannot be turned into SQL injection. Only ids shaped `TXN-<digits>` are accepted |
| **No answer leakage** | The label columns FinRisk is graded on (`fraud_label`, `label_source`, `fraud_rule_name`) are never read |
| **A refusal is final, a case is never lost** | Any "no" from FinGuard ends the AI's work, and the alert goes to an analyst with the reason and FinGuard's audit record id (`src/agents/handoff.py`). Blocking unsafe text from the AI and losing the case are different things: the first is right, the second never happens |
| **Licensed text stays local** | UAE and FATF texts and the vector index are gitignored, so only public-domain law is committed |
| **A person decides** | FinIntel drafts; an analyst decides whether a SAR is filed |

---

## Getting started

**Needs:** Python 3.10; [FinGuard](https://github.com/Hanah7511/Finguard-LLM-Guardrails-Gateway) cloned and installed in its own `.venv`; FinRisk's table in SQL Server Express (for the agent); ODBC Driver 17 for SQL Server.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

copy .env.example .env     # set FINGUARD_DIR, AGENT_KEY_INVESTIGATION and AGENT_KEY_COMPLIANCE (same keys as in FinGuard's .env)
```

```bash
# Law retrieval
python -m src.rag.build_index
python -m src.rag.query "When must a bank file a suspicious activity report?"

# Investigation agent
python -m src.tools.transaction_lookup TXN-1           # the tool on its own
python -m src.tools.money_trail CUST-52                # the money trail on its own
python -m src.finguard_client                          # can FinIntel reach FinGuard?
python -m src.agents.investigation_agent ALT-2026-901  # the agent on one alert

# IBM's labelled AML data into DuckDB, once (set IBM_AML_DIR in .env first)
python -m src.data_sources.ibm_store

# Both agents on one alert (Investigation, then Compliance)
python -m src.run_alert ALT-2026-901

# Tests (no FinGuard, SQL Server or search model needed)
python -m pytest tests -q                              # 104 passed

# Law retrieval eval (needs the index)
python -m evals.run_retrieval_eval                     # compare with the baseline (answerable and unanswerable questions)
python -m evals.run_retrieval_eval --review            # a sheet for checking the questions by eye
```

---

## Project structure

```
finintel-sentinel-ai/
├── src/
│   ├── chunking/           chunker.py: splits law sections, keeps citations            ✅
│   ├── embeddings/         embedder.py: local MiniLM embeddings                         ✅
│   ├── vector_store/       chroma_store.py (index, hybrid search), keyword_search.py (BM25, RRF) ✅
│   ├── rag/                build_index.py, query.py, law_cache.py                       ✅
│   ├── data_sources/       source.py (the layer, DATA_SOURCE), finrisk.py, ibm_store.py (IBM in DuckDB) ✅
│   ├── tools/              transaction_lookup.py, money_trail.py (payments graph)        ✅
│   ├── agents/             investigation_agent.py, compliance_agent.py ✅ · summarization ⬜
│   ├── finguard_client.py  starts FinGuard's MCP server, signs each call               ✅
│   ├── run_trace.py        step timer: time per step, with FinGuard's share            ✅
│   └── run_alert.py        runs both agents on one alert                               ✅
├── data/
│   ├── knowledge_base/     us_aml_regulations.json (committed) · local UAE/FATF file (not committed)
│   └── alerts/             sample_alerts.json: alerts in FinGuard's alert format
├── evals/                  retrieval_eval_set.json, no_answer_set.json, run_retrieval_eval.py, retrieval_baseline.json
├── tests/                  lookup, search, cache, eval and agent tests
├── vector_db/              the ChromaDB index, rebuilt locally (not committed)
├── .env.example            FINGUARD_DIR and the agent keys (.env itself is never committed)
├── requirements.txt        exact versions
└── LICENSE                 MIT
```

---

## Tech stack

| Layer | Used now | Planned |
|---|---|---|
| Agents | LangGraph | An LLM (OpenAI API) for the Summarization agent, then for tool choice |
| Guardrails | FinGuard over MCP (stdio) | The same for all three agents |
| Law retrieval | Sentence Transformers (all-MiniLM-L6-v2), ChromaDB, BM25 keyword search with rank fusion (own code), a retrieval eval with a regression baseline | Re-ranking if the eval shows it helps; new questions written without seeing the results |
| Records | SQL Server, SQLAlchemy, pyodbc | Customer history queries |
| Money trail | NetworkX, over FinRisk's payments table | A time limit on circles; a graph database only if the data outgrows memory |
| Reliability | Law-search cache (JSON file, cleared on rebuild) | Retry with backoff, safe fallback, confidence score, cost and token tracking per alert |
| Testing | pytest | End-to-end tests across all three agents |
| Serving | Command line | FastAPI, Docker |

---

## Roadmap

- [x] **Phase 1, law retrieval:** chunking, embeddings, ChromaDB, search with citations, US/UAE/FATF sources, one chunk per section, retrieval eval with a baseline, hybrid search (vectors plus BM25), minimum similarity
- [x] **Phase 2, Investigation agent (fixed steps):** FinGuard client, SQL tool, LangGraph graph, tests
- [x] **Phase 3, Compliance agent (fixed steps):** sanctions screening of every party, law search for the alert's pattern, law-search cache
- [ ] **Phase 4, Summarization agent (first LLM):** SAR draft; FinGuard grounding of each legal claim and final check; retry with backoff, safe fallback, confidence score, cost and tokens per alert
- [ ] **Phase 5, richer investigation:** money trail ✅; customer history tool, then an LLM that chooses between the tools
- [ ] **Phase 6, end to end:** FinRisk exports real alerts; one run from alert to SAR draft; retrieval and agent evaluation; FastAPI and Docker

---

## Known limits

- Two of the three agents are built, both as fixed steps; there is no LLM in FinIntel yet.
- The money trail has no time limit on a circle: CUST-52's money took six months to come back. Only the bank's customers' payments are in the data, so the trail stops at outside accounts.
- FinRisk's table has no names, so the party in the sample alert is a made-up company, added to show sanctions screening by token.
- The law questions are templates for a few patterns (the SAR rule, structuring, cash reporting). Other patterns get only the SAR rule for now.
- The sample alert is written by hand from a payment's row, because FinRisk does not export alerts yet.
- The payment used in the example run has no personal data, so the run shows no masking. The tests check that only FinGuard's masked text is kept.
- The retrieval eval's 33 answer keys were written by the developer with AI help and are not yet all checked by a second person; the eval prints how many are unchecked. 33 questions is a small set, so one question moves the score by 3 points.
- The UAE and FATF scores are only reproducible on a computer that has the local law file; elsewhere those questions are skipped.
- The law corpus is small and English only. UAE and FATF texts are only on a computer that has the local file.

---

*Part of the Financial Risk Intelligence Platform: [FinRisk](https://github.com/Hanah7511/Finrisk-Intelligence-Platform) · [FinGuard](https://github.com/Hanah7511/Finguard-LLM-Guardrails-Gateway) · FinIntel*
