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
8. [The SAR draft](#the-sar-draft)
9. [Built: law retrieval](#built-law-retrieval)
10. [Built: Investigation agent](#built-investigation-agent)
11. [Security and data handling](#security-and-data-handling)
12. [Getting started](#getting-started)
13. [Project structure](#project-structure)
14. [Tech stack](#tech-stack)
15. [Roadmap](#roadmap)
16. [Known limits](#known-limits)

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
| FinGuard client: starts FinGuard's MCP server, signs every call with the agent's key | ✅ Built |
| SQL tool: look up one payment in FinRisk's SQL Server | ✅ Built |
| Investigation agent (LangGraph, fixed steps, every step through FinGuard) | ✅ Built |
| Tests: 21, with a fake FinGuard and an in-memory database | ✅ Built |
| Compliance agent: sanctions screening and law search | 🟡 Next |
| Summarization agent: SAR draft written by an LLM, checked by FinGuard | ⬜ Planned |
| Graph tool: follow the money trail through FinRisk's transaction graph | ⬜ Planned |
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
        T4["Vector RAG<br/>law search"]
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
    class I,T1,T4,DB,V,FG built
    class C next
    class S,T2,T3,G,R planned
```

### How an alert moves through the system

1. **FinRisk raises an alert** with its risk score, severity and signals (structuring flag, velocity, amount, country...).
2. **Investigation agent** works out what happened: it looks up the transaction, the customer's history and the money trail. Every result is masked by FinGuard before the agent keeps it.
3. **Compliance agent** screens every person and company against sanctions lists, and searches the law for the rules that match the pattern (for example structuring, or the cash reporting rule).
4. **Summarization agent** writes the SAR draft. FinGuard checks each legal claim against the law it cites, and runs a final check on the whole report.
5. **A human analyst** reads the draft, sees the real values that FinGuard masked (only an analyst can unmask them), and decides whether to file.

If FinGuard says no at any step, the run stops. The agents never carry on after a refusal.

---

## Hybrid retrieval: vector, graph and SQL

An investigation needs three different kinds of information. Each one is fetched in the way that fits its shape:

| Information | Example question | How FinIntel gets it | Why this method | Status |
|---|---|---|---|---|
| **The law** (text) | "When must a bank file a SAR?" | **Vector RAG**: search the law by meaning; every answer carries its citation | Law is text. Search by meaning finds the right rule even when the question uses different words | ✅ Built |
| **The records** (rows) | "How much was paid, when, from where? How old is the account?" | **SQL tool**: a fixed, read-only query to FinRisk's SQL Server | Records are exact values. A query returns them exactly; nothing is guessed | ✅ Started (one payment by id) |
| **The money trail** (connections) | "Who did this account send money to? Is any of them two steps from a sanctioned party? Does money go round in a circle?" | **Graph tool**: query FinRisk's transaction graph directly (accounts as nodes, payments as edges) | Laundering hides in the connections between accounts. A graph answers multi-step questions that rows and text cannot | ⬜ Planned |

**Why not Graph RAG over the law?** In AML, the important relationships are in the *transaction data*, not in the law text. Querying the transaction graph directly gives exact links that an auditor can check, instead of links an LLM pulled out of text. The law corpus is small and already organised by citation, so plain vector search is enough for it. This was a deliberate design decision: graph where the connections are, vectors where the meaning is.

---

## The three agents

| | Investigation agent | Compliance agent | Summarization agent |
|---|---|---|---|
| **Job** | What happened, and who is involved | Are any parties sanctioned; which law applies | Write the SAR draft |
| **Tools** | `transaction_lookup` ✅, `customer_history`, graph tool | `sanctions_check` (FinGuard), `rag_retrieval` (law search ✅) | `report_template` |
| **FinGuard checks** | risk triage, tool permission, personal data masking, hidden instructions in results | sanctions screening, tool permission | grounding of every legal claim, final check |
| **LLM?** | Not yet: one tool, nothing to choose. An LLM is added once it has several tools to choose between | No: fixed steps | Yes: writing the draft is language work |
| **Status** | ✅ Built (fixed steps) | 🟡 Next | ⬜ Planned |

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
      ↓ query   question → top 3 chunks with jurisdiction, citation, similarity and official source link
```

| Source | Jurisdiction | Sections | In the repo? |
|---|---|---|---|
| US federal law (31 U.S.C. 5324; 31 CFR 1010.100, .230, .311, .313, .314, .410; 1020.320): cash reporting, aggregation, structuring, beneficial ownership, record keeping, the bank SAR rule | US | 34 | Yes: public domain |
| Federal Decree-Law No. 10 of 2025 (official English translation) and CBUAE Guidance on Transaction Monitoring and Sanctions Screening | UAE | 69 | No: kept local until the terms of use are confirmed |
| FATF Recommendations (R.1, 6, 10, 11, 12, 16, 19, 20, 24) | International | 9 | No: copyrighted |

All 112 sections become 293 chunks (US law only: 34 sections, 74 chunks). Each entry records its source URL and retrieval date. `--in US | UAE | International` limits a search to one jurisdiction.

**Examples:**
- "When must a bank file a suspicious activity report?" returns 31 CFR 1020.320(a), (b) and (e).
- "Customer splits cash deposits to avoid the 10000 dollar report" returns the aggregation rule, the legal definition of structuring and the cash reporting rule, though the question never says "structuring".
- With `--in UAE`, "When must suspicious transactions be reported to the FIU?" returns the CBUAE guidance on filing with the UAE Financial Intelligence Unit.
- "Politically exposed persons enhanced due diligence" returns FATF Recommendation 12.

---

## Built: Investigation agent

One alert in; masked facts about the payment out.

```
alert (data/alerts/sample_alerts.json)
   ↓ 1. finguard_assess_risk               FinGuard scores the alert       "block"     → stop
   ↓ 2. finguard_validate_tool_call        may I run transaction_lookup?   refused     → stop
   ↓ 3. transaction_lookup                 one payment from FinRisk's SQL Server
   ↓    finguard_pii_and_compliance_check  mask personal data, look for    not safe    → stop
   ↓                                       hidden instructions
masked facts, ready for the next agent
```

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

**Why there is no LLM in it yet:** in an agent, the LLM's job is to choose which tool to call. This agent has one tool, so there is nothing to choose. Building it as fixed steps first proved the connections (FinIntel → FinGuard → SQL Server → masked result) without an LLM's cost and risks. The graph is built with LangGraph so an LLM can be added later without a rewrite.

---

## Security and data handling

| Rule | How it is done |
|---|---|
| **FinGuard stays separate** | FinIntel starts FinGuard's MCP server as its own program, with FinGuard's own Python and settings, and passes it none of FinIntel's secrets |
| **Agents never handle their keys** | The FinGuard client adds the agent's name and key to each call in code. The key is never in a prompt or a tool parameter, and is hidden when the session is printed |
| **Raw data is never kept** | A tool result is masked by FinGuard in the same step it is read. Only the masked text enters the agent's state |
| **The database is read-only** | One fixed query with the id passed as a parameter, so it cannot be turned into SQL injection. Only ids shaped `TXN-<digits>` are accepted |
| **No answer leakage** | The label columns FinRisk is graded on (`fraud_label`, `label_source`, `fraud_rule_name`) are never read |
| **A refusal is final** | Any "no" from FinGuard ends the run |
| **Licensed text stays local** | UAE and FATF texts and the vector index are gitignored, so only public-domain law is committed |
| **A person decides** | FinIntel drafts; an analyst decides whether a SAR is filed |

---

## Getting started

**Needs:** Python 3.10; [FinGuard](https://github.com/Hanah7511/Finguard-LLM-Guardrails-Gateway) cloned and installed in its own `.venv`; FinRisk's table in SQL Server Express (for the agent); ODBC Driver 17 for SQL Server.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

copy .env.example .env     # set FINGUARD_DIR and AGENT_KEY_INVESTIGATION (same key as in FinGuard's .env)
```

```bash
# Law retrieval
python -m src.rag.build_index
python -m src.rag.query "When must a bank file a suspicious activity report?"

# Investigation agent
python -m src.tools.transaction_lookup TXN-1           # the tool on its own
python -m src.finguard_client                          # can FinIntel reach FinGuard?
python -m src.agents.investigation_agent ALT-2026-901  # the agent on one alert

# Tests (no FinGuard or SQL Server needed)
python -m pytest tests -q                              # 21 passed
```

---

## Project structure

```
finintel-sentinel-ai/
├── src/
│   ├── chunking/           chunker.py: splits law sections, keeps citations            ✅
│   ├── embeddings/         embedder.py: local MiniLM embeddings                         ✅
│   ├── vector_store/       chroma_store.py: ChromaDB index and search                   ✅
│   ├── rag/                build_index.py, query.py                                     ✅
│   ├── tools/              transaction_lookup.py: one payment from SQL Server           ✅
│   ├── agents/             investigation_agent.py ✅ · compliance, summarization        ⬜
│   └── finguard_client.py  starts FinGuard's MCP server, signs each call               ✅
├── data/
│   ├── knowledge_base/     us_aml_regulations.json (committed) · local UAE/FATF file (not committed)
│   └── alerts/             sample_alerts.json: alerts in FinGuard's alert format
├── tests/                  lookup and agent tests
├── vector_db/              the ChromaDB index, rebuilt locally (not committed)
├── .env.example            FINGUARD_DIR and the agent key (.env itself is never committed)
├── requirements.txt        exact versions
└── LICENSE                 MIT
```

---

## Tech stack

| Layer | Used now | Planned |
|---|---|---|
| Agents | LangGraph | An LLM (OpenAI API) for the Summarization agent, then for tool choice |
| Guardrails | FinGuard over MCP (stdio) | The same for all three agents |
| Law retrieval | Sentence Transformers (all-MiniLM-L6-v2), ChromaDB | A retrieval evaluation set; re-ranking if the evaluation shows a need |
| Records | SQL Server, SQLAlchemy, pyodbc | Customer history queries |
| Money trail | — | NetworkX over FinRisk's transaction graph |
| Testing | pytest | End-to-end tests across all three agents |
| Serving | Command line | FastAPI, Docker |

---

## Roadmap

- [x] **Phase 1, law retrieval:** chunking, embeddings, ChromaDB, search with citations, US/UAE/FATF sources
- [x] **Phase 2, Investigation agent (fixed steps):** FinGuard client, SQL tool, LangGraph graph, tests
- [ ] **Phase 3, Compliance agent (fixed steps):** sanctions screening of every party, law search for the alert's pattern
- [ ] **Phase 4, Summarization agent (first LLM):** SAR draft; FinGuard grounding of each legal claim and final check
- [ ] **Phase 5, richer investigation:** customer history tool, graph tool for the money trail, then an LLM that chooses between the tools
- [ ] **Phase 6, end to end:** FinRisk exports real alerts; one run from alert to SAR draft; retrieval and agent evaluation; FastAPI and Docker

---

## Known limits

- Only the Investigation agent is built, and it has one tool and no LLM yet.
- The sample alert is written by hand from a payment's row, because FinRisk does not export alerts yet.
- The payment used in the example run has no personal data, so the run shows no masking. The tests check that only FinGuard's masked text is kept.
- Law retrieval has no evaluation set yet, so its quality is shown by examples, not measured.
- The law corpus is small and English only. UAE and FATF texts are only on a computer that has the local file.
- This is a portfolio project. It has not been through an outside security review and is not meant for real customer data as it is.

---

*Part of the Financial Risk Intelligence Platform: [FinRisk](https://github.com/Hanah7511/Finrisk-Intelligence-Platform) · [FinGuard](https://github.com/Hanah7511/Finguard-LLM-Guardrails-Gateway) · FinIntel*
