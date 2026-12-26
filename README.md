# Industry-Style Agentic RAG with LangGraph

An **industry-style Agentic Retrieval-Augmented Generation (RAG)** workflow built with **LangGraph**, **Groq**, **Pinecone**, **HuggingFace Embeddings**, and **Tavily Web Search**.

Unlike a basic RAG pipeline that blindly queries a vector store and generates an answer, this system **routes questions**, **checks private knowledge base (KB) evidence first**, **grades retrieval quality**, **falls back to live web search** when internal evidence is weak, **rewrites queries with a retry guard**, and **tracks the exact source type** used for every answer.

---

## Architecture & Workflow (All Concepts)

The following Mermaid diagram illustrates both the **offline indexing pipeline** and the **runtime LangGraph `StateGraph` workflow**, including structured outputs, conditional routing, grading, query rewriting, retry guards, and grounded generation:

```mermaid
flowchart TD
    %% Offline Indexing Pipeline
    subgraph INDEXING["1. Offline Knowledge Base Indexing Pipeline"]
        SRC["Web Source<br/>LangGraph Agentic RAG Docs"] --> LOADER["WebBaseLoader<br/>(Document Loading)"]
        LOADER --> SPLIT["RecursiveCharacterTextSplitter<br/>(chunk_size=1000, overlap=150)"]
        SPLIT --> EMB["HuggingFaceEmbeddings<br/>all-MiniLM-L6-v2 (384-dim, normalized)"]
        EMB --> PC["Pinecone Serverless Vector DB<br/>index: industry-agentic-rag-kb<br/>namespace: langgraph-agentic-rag"]
    end

    %% Runtime Agentic RAG Graph
    subgraph RUNTIME["2. Runtime Agentic RAG Workflow (LangGraph StateGraph)"]
        START(["START"]) --> ROUTER["route_question<br/>Structured Output: RouteDecision<br/>(kb | direct)"]
        ROUTER --> ROUTE_DEC{"route_after_router"}

        %% Direct Path
        ROUTE_DEC -- "direct<br/>(greetings / simple chat)" --> DIRECT["direct_answer<br/>source_used: direct"]
        DIRECT --> END_NODE(["END"])

        %% KB Retrieval Path
        ROUTE_DEC -- "kb<br/>(RAG / LangGraph docs)" --> RET_KB["retrieve_kb<br/>Top-k Retriever (k=4)"]
        PC -. "Vector Similarity Search" .-> RET_KB

        RET_KB --> GRADE_KB["grade_kb_evidence<br/>Structured Output: EvidenceGrade<br/>(good | weak)"]
        GRADE_KB --> KB_DEC{"decide_after_kb_grade"}

        KB_DEC -- "good" --> GEN_KB["generate_from_kb<br/>Grounded Answer<br/>source_used: private_kb"]
        GEN_KB --> END_NODE

        %% Web Fallback Path
        KB_DEC -- "weak" --> WEB["search_web<br/>TavilySearch (max_results=5)"]
        WEB --> GRADE_WEB["grade_web_evidence<br/>Structured Output: EvidenceGrade<br/>(good | weak)"]
        GRADE_WEB --> WEB_DEC{"decide_after_web_grade<br/>(Retry Guard: MAX_RETRIES = 1)"}

        WEB_DEC -- "good" --> GEN_WEB["generate_from_web<br/>Grounded Answer + URLs<br/>source_used: web_search"]
        GEN_WEB --> END_NODE

        %% Query Rewrite Loop
        WEB_DEC -- "weak &amp; retry_count &lt; MAX_RETRIES" --> REWRITE["rewrite_query<br/>Optimize query &amp; retry_count += 1"]
        REWRITE -- "Retry KB with rewritten query" --> RET_KB

        %% Insufficient Evidence Fallback
        WEB_DEC -- "weak &amp; retry_count &gt;= MAX_RETRIES" --> INSUFF["answer_insufficient<br/>Safe refusal<br/>source_used: insufficient_evidence"]
        INSUFF --> END_NODE
    end

    %% Shared State Box
    subgraph STATE["Shared Graph State: AgentState (TypedDict)"]
        S1["question: str"]
        S2["current_query: str"]
        S3["kb_docs: list[Document]"]
        S4["web_results: str"]
        S5["kb_grade: str | web_grade: str"]
        S6["answer: str | source_used: str"]
        S7["retry_count: int"]
    end

    %% Styling
    classDef nodeBox fill:#1e293b,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc
    classDef decision fill:#312e81,stroke:#818cf8,stroke-width:1.5px,color:#f8fafc
    classDef terminal fill:#064e3b,stroke:#34d399,stroke-width:1.5px,color:#f8fafc
    classDef storage fill:#78350f,stroke:#fbbf24,stroke-width:1.5px,color:#f8fafc
    classDef fallback fill:#7f1d1d,stroke:#f87171,stroke-width:1.5px,color:#f8fafc

    class LOADER,SPLIT,EMB,ROUTER,RET_KB,GRADE_KB,WEB,GRADE_WEB,REWRITE,GEN_KB,GEN_WEB,DIRECT nodeBox
    class ROUTE_DEC,KB_DEC,WEB_DEC decision
    class START,END_NODE terminal
    class PC storage
    class INSUFF fallback
```

---

## Core Concepts

| Concept | Implementation | Purpose |
| :--- | :--- | :--- |
| **Document Loading & Chunking** | `WebBaseLoader` + `RecursiveCharacterTextSplitter` | Ingests LangGraph docs and splits them into overlapping chunks (`chunk_size=1000`, `chunk_overlap=150`). |
| **Local Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | Generates normalized 384-dimensional embeddings locally at zero API cost. |
| **Private Vector Store** | Pinecone Serverless (`aws`, `us-east-1`) | Stores and retrieves private KB chunks using cosine similarity (`k=4`). |
| **Structured Outputs** | Pydantic (`RouteDecision`, `EvidenceGrade`) with JSON mode | Forces deterministic LLM routing (`kb` / `direct`) and grading (`good` / `weak`). |
| **Question Routing** | `route_question` → `route_after_router` | Sends simple chat/greetings to `direct_answer` and technical questions to `retrieve_kb`. |
| **Private KB First** | `retrieve_kb` → `grade_kb_evidence` | Queries the trusted internal knowledge base before touching the public web. |
| **Evidence Grading** | `kb_grader_llm` & `web_grader_llm` | Prevents hallucinations by rejecting weak or incomplete retrieval results. |
| **Web Search Fallback** | `TavilySearch` (`max_results=5`) | Fetches live web context only when private KB evidence is insufficient. |
| **Query Rewriting** | `rewrite_query` | Reformulates the query for better retrieval when both KB and web results are weak, then retries KB first. |
| **Retry Guard** | `MAX_RETRIES = 1` via `retry_count` | Prevents infinite loops between rewriting and retrieval. |
| **Grounded Generation** | `generate_from_kb` / `generate_from_web` | Answers strictly from verified context with explicit source attribution and URLs (for web). |
| **Safe Fallback** | `answer_insufficient` | Refuses to fabricate an answer when neither KB nor web provides enough evidence. |
| **Source Tracking** | `source_used` in `AgentState` | Tracks whether the final response came from `private_kb`, `web_search`, `direct`, or `insufficient_evidence`. |

---

## Tech Stack

- **Orchestration:** LangGraph (`1.2.11`), LangChain (`1.3.16`), `langchain-core` (`1.6.0`)
- **LLM:** Groq (`ChatGroq`, model: `openai/gpt-oss-20b`, `temperature=0`)
- **Embeddings:** HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions)
- **Vector Database:** Pinecone (`pinecone==7.3.0`, `langchain-pinecone==0.2.13`)
- **Web Search:** Tavily (`langchain-tavily==0.2.18`)
- **Parsing & Env:** `beautifulsoup4`, `python-dotenv`, `pydantic`

---

## Project Structure

```text
Agentic-RAG/
├── Agentic_RAG.ipynb   # Main notebook with full pipeline, LangGraph workflow, and demos
├── requirments.txt     # Python dependencies
├── pyproject.toml      # Project configuration
├── uv.lock             # Locked dependency versions
├── .env                # API keys (not committed to git)
├── .gitignore
├── LICENSE
└── README.md
```

---

## Setup & Installation

### 1. Install Dependencies

Using `pip`:
```bash
pip install -r requirments.txt
```

Or using `uv`:
```bash
uv sync
```

### 2. Configure API Keys

Create a `.env` file in the project root with the required keys:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
PINECONE_API_KEY=your_pinecone_api_key
```

> If any key is missing from `.env`, the notebook will securely prompt you for it using `getpass`.

### 3. Run the Notebook

Open [`Agentic_RAG.ipynb`](Agentic_RAG.ipynb) and run the cells sequentially:
1. Load environment variables and verify API keys.
2. Load and chunk the LangGraph documentation source.
3. Initialize HuggingFace embeddings and create/load the Pinecone index (`industry-agentic-rag-kb`).
4. Initialize Groq LLM and Tavily Search tool.
5. Define `AgentState`, structured schemas, and all 10 LangGraph nodes.
6. Compile the `StateGraph` and run the demo queries.

---

## Demo Scenarios Included

The notebook tests four distinct paths through the graph:

1. **Private KB Path** — Technical question about Agentic RAG answered directly from the indexed LangGraph docs (`source_used: private_kb`).
2. **Web Search Fallback** — Question about Tavily Search where KB evidence is graded `weak`, triggering Tavily (`source_used: web_search`).
3. **Direct Answer Path** — Casual greeting routed straight to the LLM without retrieval (`source_used: direct`).
4. **Current / External Question** — Up-to-date package question resolved via Tavily with cited URLs (`source_used: web_search`).

---

## License

This project is licensed under the terms of the [LICENSE](LICENSE) file.
