/**
 * chain.ts — Steps 6–7 of the RAG pipeline (with persistent memory)
 */

import * as dotenv from "dotenv";
import { ChatOpenAI } from "@langchain/openai";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { RunnableLambda, RunnableSequence } from "@langchain/core/runnables";
import { formatDocumentsAsString } from "langchain/util/document";
import type { Document } from "@langchain/core/documents";
import { buildRetriever } from "./retriever";
import type { ChatHistory } from "./memory";
import { formatHistoryForPrompt } from "./memory";

dotenv.config();

const LLM_MODEL = process.env.OPENAI_MODEL ?? "gpt-4o-mini";

// ── Prompt Template ───────────────────────────────────────────────────────────
// มี 3 sections:
//   {history}  — การสนทนาที่ผ่านมา (จาก chat_history.json)
//   {context}  — chunks ที่ดึงจาก vector store
//   {question} — คำถามปัจจุบัน
const RAG_PROMPT = ChatPromptTemplate.fromTemplate(`
You are a helpful assistant with memory of past conversations.

CONVERSATION HISTORY (for reference):
{history}

DOCUMENT CONTEXT (retrieved from user's files):
{context}

Rules:
- Use DOCUMENT CONTEXT as your primary source when relevant.
- Use CONVERSATION HISTORY to understand follow-up questions and references like "it", "that", "the previous answer".
- If context is unrelated, answer from general knowledge and prefix with "(จาก GPT)" for Thai or "(From GPT)" for English.
- Always reply in the SAME LANGUAGE as the current question.

CURRENT QUESTION: {question}

ANSWER:`);

// ── Types ─────────────────────────────────────────────────────────────────────

export interface RAGResult {
  answer:  string;
  sources: string[];
}

export interface RAGChain {
  /** ถามคำถาม พร้อมส่ง history ปัจจุบัน */
  ask(question: string, history: ChatHistory): Promise<RAGResult>;
}

// ── Chain Builder ─────────────────────────────────────────────────────────────

export async function buildRAGChain(): Promise<RAGChain> {
  const retriever = await buildRetriever();

  const llm = new ChatOpenAI({
    model: LLM_MODEL,
    temperature: 0.2,
  });

  const outputParser = new StringOutputParser();

  const chain = RunnableSequence.from([
    RunnableLambda.from(
      async (input: { question: string; history: string }) => {
        const docs: Document[] = await retriever.invoke(input.question);
        return {
          history:  input.history,
          context:  formatDocumentsAsString(docs),
          question: input.question,
        };
      }
    ),
    RAG_PROMPT,
    llm,
    outputParser,
  ]);

  return {
    async ask(question: string, history: ChatHistory): Promise<RAGResult> {
      const historyText = formatHistoryForPrompt(history);

      // ดึง docs แยกเพื่อเอา source
      const docs: Document[] = await retriever.invoke(question);
      const answer = await chain.invoke({
        question,
        history: historyText,
      });

      const sources = [
        ...new Set(
          docs
            .map((d) => d.metadata?.source as string | undefined)
            .filter((s): s is string => !!s)
            .map((s) => s.split(/[\\/]/).pop() ?? s)
        ),
      ];

      return { answer, sources };
    },
  };
}
