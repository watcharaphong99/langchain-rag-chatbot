# LangChain RAG Chatbot — TypeScript Template

> Minimal but production-ready RAG (Retrieval-Augmented Generation) chatbot.  
> Ask questions against your own `.txt` or `.pdf` files using LangChain + OpenAI + HNSWLib.

---

## 1. Project Structure

```
langchain-rag/
├── src/
│   ├── ingest.ts       # Steps 1–4: Load → Split → Embed → Store
│   ├── retriever.ts    # Step 5:    Load HNSWLib, build retriever
│   ├── chain.ts        # Steps 6–7: Prompt + LLM = RAG chain
│   └── main.ts         # Entry point: interactive CLI REPL
├── docs/
│   └── sample.txt      # Drop your .txt / .pdf files here
├── vector_store/       # Auto-created by ingest.ts (local vector index)
├── .env.example        # Copy to .env and fill in your API key
├── package.json
├── tsconfig.json
└── README.md
```

**Data flow:**

```
[docs/] ──ingest.ts──► [vector_store/]
                              │
[user question] ──main.ts──► retriever.ts ──► chain.ts ──► [answer]
```

---

## 2. Step-by-step Implementation

### Step 1 — Load Documents (`src/ingest.ts`)

```typescript
const loader = new TextLoader("./docs/sample.txt");
const docs = await loader.load();
// Each Document = { pageContent: string, metadata: { source: string } }
```

`TextLoader` reads `.txt` files; `PDFLoader` reads `.pdf` files page by page.

### Step 2 — Split into Chunks (`src/ingest.ts`)

```typescript
const splitter = new RecursiveCharacterTextSplitter({
  chunkSize: 500,     // ~125 tokens per chunk
  chunkOverlap: 100,  // 100-char overlap prevents losing context at boundaries
});
const chunks = await splitter.splitDocuments(docs);
```

Large documents are split into smaller pieces so each chunk fits in the LLM context and is semantically focused.

### Step 3 — Generate Embeddings (`src/ingest.ts`)

```typescript
const embeddings = new OpenAIEmbeddings({
  model: "text-embedding-3-small",
});
```

OpenAI converts each chunk's text into a 1536-dimension float vector.

### Step 4 — Store in HNSWLib (`src/ingest.ts`)

```typescript
const vectorStore = await HNSWLib.fromDocuments(chunks, embeddings);
await vectorStore.save("./vector_store");
```

HNSWLib builds an in-memory vector index and saves it to disk for reuse.

### Step 5 — Retrieve Relevant Chunks (`src/retriever.ts`)

```typescript
const retriever = vectorStore.asRetriever({ k: 4 });
const docs = await retriever.invoke("What is RAG?");
// Returns the 4 most semantically similar chunks
```

### Step 6 — Build the Prompt (`src/chain.ts`)

```typescript
const RAG_PROMPT = ChatPromptTemplate.fromTemplate(`
  Context: {context}
  Question: {question}
  Answer:`);
```

The retrieved chunks are injected as `{context}` to ground the LLM's answer.

### Step 7 — Generate Answer with LLM (`src/chain.ts`)

```typescript
const chain = RunnableSequence.from([
  { context: retriever, question: passthrough },
  RAG_PROMPT,
  new ChatOpenAI({ model: "gpt-4o-mini", temperature: 0 }),
  new StringOutputParser(),
]);
const answer = await chain.invoke({ question: "What is RAG?" });
```

---

## 3. Core Concepts Explained

### What is RAG?

**RAG (Retrieval-Augmented Generation)** is a technique that makes an LLM answer questions using your own private documents — not just its training data.

Instead of relying on the model's "memorized" knowledge, RAG works in two phases:

- **Indexing** (offline, run once): Chop documents → embed → store in vector DB  
- **Querying** (online, every request): Embed question → find similar chunks → inject into prompt → LLM answers

This prevents hallucination because the LLM is told: *"Answer ONLY using this context."*

### What is an Embedding?

An **embedding** is a list of numbers (a vector) that represents the *meaning* of a piece of text.

```
"What is LangChain?"  →  [0.021, -0.134, 0.882, ...]  (1536 numbers)
"LangChain overview"  →  [0.019, -0.131, 0.879, ...]  (very similar!)
"What is the weather?" →  [0.723,  0.044, -0.201, ...] (very different)
```

The key insight: **texts with similar meaning produce similar vectors**, regardless of exact wording.

### What is Vector Search?

**Vector search** finds the stored chunks whose embeddings are closest to the query embedding, using cosine similarity or L2 distance.

```
Query: "How does LangChain handle memory?"
  → embed query
  → compare against all stored chunk vectors
  → return top-4 closest (most semantically relevant) chunks
```

HNSWLib does this efficiently using approximate nearest-neighbor search.

### How LangChain Connects Everything

LangChain provides the **glue** between all these pieces:

| Component | LangChain Class |
|---|---|
| Load files | `TextLoader`, `PDFLoader` |
| Split text | `RecursiveCharacterTextSplitter` |
| Create embeddings | `OpenAIEmbeddings` |
| Store & search | `HNSWLib` |
| Retrieve chunks | `VectorStoreRetriever` |
| Build prompt | `ChatPromptTemplate` |
| Call LLM | `ChatOpenAI` |
| Parse output | `StringOutputParser` |
| Wire it all | `RunnableSequence` (LCEL) |

LCEL's pipe syntax (`|`) makes the chain readable and composable — you can swap any component without rewriting the rest.

---

## 4. How to Run

### Prerequisites

- Node.js 18+
- An OpenAI API key

### Install

```bash
cd langchain-rag
npm install
```

### Configure

```bash
cp .env.example .env
# Edit .env and set your OPENAI_API_KEY
```

### Add your documents

Drop any `.txt` or `.pdf` files into the `docs/` folder.

### Ingest (build the vector index)

```bash
npm run ingest
# Output: ✅ Vector store saved to: ./vector_store
```

> Run this again whenever you add or change documents.

### Chat

```bash
npm run chat
# > What is RAG?
# Bot: RAG stands for Retrieval-Augmented Generation...
```

### Build for production

```bash
npm run build   # Compiles TypeScript → dist/
npm start       # Runs compiled JS
```

---

## 5. How to Extend This Project

| # | Improvement | How |
|---|---|---|
| 1 | **Add conversation memory** | Use `BufferMemory` or `ConversationSummaryMemory` to remember previous turns |
| 2 | **REST API** | Wrap `chain.ask()` in an Express or Fastify endpoint — ready for frontend integration |
| 3 | **Web UI** | Add a Next.js or React frontend; stream responses with `chain.stream()` |
| 4 | **Multi-file & multi-format** | Add loaders for `.docx`, `.csv`, `.html`, web pages (`CheerioWebBaseLoader`) |
| 5 | **Cloud vector store** | Replace HNSWLib with Pinecone, Weaviate, or Chroma for persistence at scale |
| 6 | **Metadata filtering** | Filter chunks by date, author, or category before similarity search |
| 7 | **Re-ranking** | Add a Cohere Rerank step after retrieval for higher precision |
| 8 | **Observability** | Integrate LangSmith for tracing every chain run end-to-end |
| 9 | **Auth + multi-tenancy** | Isolate each user's vector store so they only see their own data |
| 10 | **Streaming answers** | Use `chain.stream()` + Server-Sent Events to print tokens as they arrive |

---

## Reuse Checklist

This template is a solid foundation for:

- ✅ Internal knowledge base / company wiki Q&A
- ✅ Customer support bot grounded on product docs
- ✅ Legal / compliance document analysis
- ✅ Research assistant over academic PDFs
- ✅ Personal second-brain over your notes

The only things to change per project: the **documents** in `docs/`, and the **system prompt** in `chain.ts`.
