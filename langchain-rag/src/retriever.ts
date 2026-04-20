/**
 * retriever.ts — Step 5 of the RAG pipeline
 *
 * Loads a pre-built FAISS vector store from disk and wraps it
 * as a LangChain Retriever for similarity search.
 *
 * Why a separate module?
 *   - The vector store is expensive to load (disk I/O + model init)
 *   - By isolating it here, chain.ts and main.ts stay clean
 *   - Makes it easy to swap FAISS for Pinecone/Chroma/Weaviate later
 */

import * as dotenv from "dotenv";
import { HNSWLib } from "@langchain/community/vectorstores/hnswlib";
import { OpenAIEmbeddings } from "@langchain/openai";
import type { VectorStoreRetriever } from "@langchain/core/vectorstores";
import type { Document } from "@langchain/core/documents";

dotenv.config();

const VECTOR_STORE_DIR = process.env.VECTOR_STORE_DIR ?? "./vector_store";
const EMBEDDING_MODEL = process.env.OPENAI_EMBEDDING_MODEL ?? "text-embedding-3-small";
// How many chunks to return per query — more = richer context, but more tokens
const TOP_K = parseInt(process.env.TOP_K ?? "4", 10);

/**
 * Loads the FAISS index from disk and returns a configured retriever.
 * Call this once at startup and reuse the returned retriever.
 */
export async function buildRetriever(): Promise<VectorStoreRetriever<HNSWLib>> {
  const embeddings = new OpenAIEmbeddings({ model: EMBEDDING_MODEL });

  // Load the index that was created by ingest.ts
  const vectorStore = await HNSWLib.load(VECTOR_STORE_DIR, embeddings);

  return vectorStore.asRetriever({
    k: TOP_K,
    searchType: "similarity",
  });
}

/**
 * Convenience helper: retrieve top-k chunks for a given query string.
 * Useful for debugging — lets you see what the retriever actually finds.
 */
export async function retrieveChunks(query: string): Promise<Document[]> {
  const retriever = await buildRetriever();
  return retriever.invoke(query);
}
