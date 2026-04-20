/**
 * ingest.ts — Step 1–4 of the RAG pipeline
 *
 * Responsibilities:
 *   1. Load documents from disk (txt or pdf)
 *   2. Split them into overlapping chunks
 *   3. Generate embeddings for each chunk via OpenAI
 *   4. Persist the FAISS vector store to disk
 *
 * Run this ONCE (or whenever docs change):
 *   npx ts-node src/ingest.ts
 */

import * as fs from "fs";
import * as path from "path";
import * as dotenv from "dotenv";

// LangChain document loaders
import { TextLoader } from "langchain/document_loaders/fs/text";
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";

// Splits long text into smaller, overlapping chunks
import { RecursiveCharacterTextSplitter } from "langchain/text_splitter";

import { OpenAIEmbeddings } from "@langchain/openai";

// HNSWLib — vector store ที่รองรับ Windows ได้ดี ไม่ต้องการ native build tools
import { HNSWLib } from "@langchain/community/vectorstores/hnswlib";

import type { Document } from "@langchain/core/documents";

dotenv.config();

// ── Config ────────────────────────────────────────────────────────────────────
const DOCS_DIR = process.env.DOCS_DIR ?? "./docs";
const VECTOR_STORE_DIR = process.env.VECTOR_STORE_DIR ?? "./vector_store";
const EMBEDDING_MODEL = process.env.OPENAI_EMBEDDING_MODEL ?? "text-embedding-3-small";

// Chunk size: ~800 chars ≈ ~200 tokens — ใหญ่พอให้ได้ context ครบ
const CHUNK_SIZE = 800;
// Overlap ใหญ่ขึ้นเพื่อไม่ให้ข้อมูลหายตรงขอบ chunk
const CHUNK_OVERLAP = 150;

// ── Helpers ───────────────────────────────────────────────────────────────────

/** Load all .txt and .pdf files from a directory */
async function loadDocuments(dir: string): Promise<Document[]> {
  if (!fs.existsSync(dir)) {
    throw new Error(`Docs directory not found: ${dir}`);
  }

  const files = fs.readdirSync(dir);
  const docs: Document[] = [];

  for (const file of files) {
    const filePath = path.join(dir, file);
    const ext = path.extname(file).toLowerCase();

    if (ext === ".txt") {
      const loader = new TextLoader(filePath);
      const loaded = await loader.load();
      docs.push(...loaded);
      console.log(`  ✔ Loaded TXT: ${file} (${loaded.length} doc(s))`);
    } else if (ext === ".pdf") {
      // PDFLoader splits by page by default — each page becomes one Document
      const loader = new PDFLoader(filePath, { splitPages: true });
      const loaded = await loader.load();
      docs.push(...loaded);
      console.log(`  ✔ Loaded PDF: ${file} (${loaded.length} page(s))`);
    } else {
      console.log(`  ⚠ Skipped unsupported file: ${file}`);
    }
  }

  if (docs.length === 0) {
    throw new Error(`No .txt or .pdf files found in: ${dir}`);
  }

  return docs;
}

/** Split documents into chunks */
async function splitDocuments(docs: Document[]): Promise<Document[]> {
  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: CHUNK_SIZE,
    chunkOverlap: CHUNK_OVERLAP,
    // Try to split at natural boundaries first
    separators: ["\n\n", "\n", ".", " ", ""],
  });

  const chunks = await splitter.splitDocuments(docs);
  return chunks;
}

// ── Main ──────────────────────────────────────────────────────────────────────

async function main(): Promise<void> {
  console.log("=== RAG Ingest Pipeline ===\n");

  // Step 1: Load documents
  console.log(`[1/4] Loading documents from: ${DOCS_DIR}`);
  const docs = await loadDocuments(DOCS_DIR);
  console.log(`      Total raw documents: ${docs.length}\n`);

  // Step 2: Split into chunks
  console.log("[2/4] Splitting documents into chunks...");
  const chunks = await splitDocuments(docs);
  console.log(`      Total chunks created: ${chunks.length}\n`);

  // Step 3: Create embeddings
  console.log(`[3/4] Generating embeddings (model: ${EMBEDDING_MODEL})...`);
  const embeddings = new OpenAIEmbeddings({
    model: EMBEDDING_MODEL,
    batchSize: 512,
  });

  // Step 4: Store in HNSWLib
  console.log("[4/4] Building HNSWLib index and saving to disk...");
  const vectorStore = await HNSWLib.fromDocuments(chunks, embeddings);

  // Persist the index so we don't re-embed every time
  fs.mkdirSync(VECTOR_STORE_DIR, { recursive: true });
  await vectorStore.save(VECTOR_STORE_DIR);

  console.log(`\n✅ Vector store saved to: ${VECTOR_STORE_DIR}`);
  console.log("   You can now run: npm run chat\n");
}

main().catch((err) => {
  console.error("Ingest failed:", err);
  process.exit(1);
});
