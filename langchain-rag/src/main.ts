/**
 * main.ts — CLI entry point with persistent memory
 */

import * as readline from "readline";
import * as dotenv from "dotenv";
import { buildRAGChain } from "./chain";
import { loadHistory, appendEntry, findCachedAnswer } from "./memory";

dotenv.config();

async function main(): Promise<void> {
  console.log("=== LangChain RAG Chatbot ===");
  console.log("Initializing — loading vector store...\n");

  // โหลด chain
  let chain;
  try {
    chain = await buildRAGChain();
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : String(err);
    console.error(`\n❌ Failed to initialize:\n   ${msg}`);
    console.error("\nHave you run 'npm run ingest' yet?\n");
    process.exit(1);
  }

  // โหลด history จากไฟล์ (ถ้ายังไม่มีจะได้ empty history)
  const history = loadHistory();
  const total = history.entries.length;

  if (total > 0) {
    console.log(`📂 Loaded ${total} previous message(s) from chat_history.json`);
    // แสดง 2 turn ล่าสุดให้รู้ว่าคุยอะไรไปก่อนหน้า
    const preview = history.entries.slice(-2);
    preview.forEach((e) => {
      console.log(`\x1b[2m   You: ${e.question}\x1b[0m`);
      console.log(`\x1b[2m   Bot: ${e.answer.slice(0, 80)}${e.answer.length > 80 ? "..." : ""}\x1b[0m`);
    });
    console.log();
  }

  console.log("✅ Ready! Type your question below (or 'exit' to quit).\n");

  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
    prompt: "You: ",
  });

  rl.prompt();

  rl.on("line", async (line: string) => {
    const question = line.trim();

    if (!question) { rl.prompt(); return; }

    if (question.toLowerCase() === "exit") {
      console.log(`Goodbye! (${history.entries.length} messages saved)\n`);
      rl.close();
      process.exit(0);
    }

    // คำสั่งพิเศษ: พิมพ์ /history เพื่อดูประวัติ
    if (question === "/history") {
      if (history.entries.length === 0) {
        console.log("(No history yet)\n");
      } else {
        console.log(`\n📜 Chat History (${history.entries.length} messages):\n`);
        history.entries.forEach((e, i) => {
          const date = new Date(e.timestamp).toLocaleString("th-TH");
          console.log(`\x1b[33m[${i + 1}] ${date}\x1b[0m`);
          console.log(`You: ${e.question}`);
          console.log(`Bot: ${e.answer.slice(0, 120)}${e.answer.length > 120 ? "..." : ""}\n`);
        });
      }
      rl.prompt();
      return;
    }

    // คำสั่งพิเศษ: พิมพ์ /clear เพื่อล้าง history
    if (question === "/clear") {
      history.entries.length = 0;
      const { saveHistory } = await import("./memory");
      saveHistory(history);
      console.log("🗑  History cleared.\n");
      rl.prompt();
      return;
    }

    try {
      // ── Cache check ────────────────────────────────────────────────────────
      const cached = findCachedAnswer(history, question);

      if (cached) {
        // เจอคำตอบเดิม — แสดงเลย ไม่เรียก API ไม่เสีย token
        const date = new Date(cached.timestamp).toLocaleString("th-TH");
        process.stdout.write(`Bot: ${cached.answer}\n`);
        if (cached.sources.length > 0) {
          console.log(`\x1b[2m     📄 Source: ${cached.sources.join(", ")}\x1b[0m`);
        }
        console.log(`\x1b[32m     ⚡ Cached answer from ${date} (no token used)\x1b[0m\n`);

      } else {
        // ไม่เจอ cache — เรียก LLM ตามปกติ
        process.stdout.write("Bot: thinking...\r");
        const { answer, sources } = await chain.ask(question, history);

        process.stdout.write(`Bot: ${answer}\n`);
        if (sources.length > 0) {
          console.log(`\x1b[2m     📄 Source: ${sources.join(", ")}\x1b[0m`);
        }
        console.log();

        // บันทึกลง chat_history.json
        appendEntry(history, { question, answer, sources });
      }

    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      console.error(`\n❌ Error: ${msg}\n`);
    }

    rl.prompt();
  });

  rl.on("close", () => process.exit(0));
}

main().catch((err) => {
  console.error("Fatal error:", err);
  process.exit(1);
});
