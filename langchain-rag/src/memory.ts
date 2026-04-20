/**
 * memory.ts — Persistent conversation history
 *
 * บันทึก Q&A ทุกคู่ลง chat_history.json
 * โหลดกลับมาทุกครั้งที่เปิดโปรแกรมใหม่
 */

import * as fs from "fs";
import * as path from "path";

// ── Types ─────────────────────────────────────────────────────────────────────

export interface ChatEntry {
  question: string;
  answer:   string;
  timestamp: string;        // ISO 8601
  sources:  string[];       // ไฟล์ที่ใช้ตอบ
}

export interface ChatHistory {
  entries: ChatEntry[];
}

// ── Config ────────────────────────────────────────────────────────────────────

const HISTORY_FILE = process.env.HISTORY_FILE ?? "./chat_history.json";

// จำนวน turn ล่าสุดที่ส่งเข้า LLM (ป้องกัน context ยาวเกิน)
export const MAX_HISTORY_IN_PROMPT = parseInt(
  process.env.MAX_HISTORY_IN_PROMPT ?? "6",
  10
);

// ── Load / Save ───────────────────────────────────────────────────────────────

/** โหลด history จากไฟล์ JSON (ถ้าไม่มีไฟล์ คืน empty history) */
export function loadHistory(): ChatHistory {
  if (!fs.existsSync(HISTORY_FILE)) {
    return { entries: [] };
  }
  try {
    const raw = fs.readFileSync(HISTORY_FILE, "utf-8");
    return JSON.parse(raw) as ChatHistory;
  } catch {
    console.warn("⚠ Could not parse chat_history.json — starting fresh.");
    return { entries: [] };
  }
}

/** บันทึก history ทั้งหมดลงไฟล์ JSON */
export function saveHistory(history: ChatHistory): void {
  const dir = path.dirname(HISTORY_FILE);
  if (dir && dir !== ".") fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(HISTORY_FILE, JSON.stringify(history, null, 2), "utf-8");
}

/** เพิ่ม entry ใหม่และ save ทันที */
export function appendEntry(
  history: ChatHistory,
  entry: Omit<ChatEntry, "timestamp">
): ChatHistory {
  const newEntry: ChatEntry = {
    ...entry,
    timestamp: new Date().toISOString(),
  };
  history.entries.push(newEntry);
  saveHistory(history);
  return history;
}

// ── Cache Lookup ──────────────────────────────────────────────────────────────

/** normalize คำถามให้เปรียบเทียบได้ (lowercase, trim, ลด whitespace) */
function normalizeQuestion(q: string): string {
  return q.toLowerCase().trim().replace(/\s+/g, " ");
}

/**
 * ค้นหาคำตอบที่เคยตอบไปแล้ว
 * - ถ้าเจอ exact match → คืน cached entry ทันที (ไม่เสีย token)
 * - ถ้าไม่เจอ → คืน null (ต้องเรียก LLM)
 */
export function findCachedAnswer(
  history: ChatHistory,
  question: string
): ChatEntry | null {
  const normalized = normalizeQuestion(question);
  // วนจากหลังสุดมาก่อน เพื่อให้ได้คำตอบล่าสุดถ้าถามซ้ำ
  for (let i = history.entries.length - 1; i >= 0; i--) {
    if (normalizeQuestion(history.entries[i].question) === normalized) {
      return history.entries[i];
    }
  }
  return null;
}

// ── Formatter ─────────────────────────────────────────────────────────────────

/**
 * แปลง N turn ล่าสุดเป็น string สำหรับใส่ใน prompt
 *
 * ตัวอย่าง output:
 *   [Turn 1]
 *   Human: LangChain คืออะไร?
 *   Assistant: LangChain คือ...
 *
 *   [Turn 2]
 *   Human: มีกี่ component?
 *   Assistant: มี 6 component หลัก...
 */
export function formatHistoryForPrompt(history: ChatHistory): string {
  const recent = history.entries.slice(-MAX_HISTORY_IN_PROMPT);
  if (recent.length === 0) return "(No previous conversation)";

  return recent
    .map(
      (e, i) =>
        `[Turn ${i + 1}]\nHuman: ${e.question}\nAssistant: ${e.answer}`
    )
    .join("\n\n");
}
