"""Lớp LLM trừu tượng cho phần đề xuất điều trị (RAG + LLM).

Chọn nhà cung cấp bằng biến môi trường:
  LLM_PROVIDER=rag     (mặc định) -> RagLLM: truy xuất thật bằng RAG+LLM/rag/core.py (xem retrieval.py);
                       LLM sinh câu trả lời bật riêng bằng RAG_LLM_BACKEND (mặc định none = chỉ truy xuất)
  LLM_PROVIDER=mock    -> MockLLM: luật viết sẵn trong knowledge.py
  LLM_PROVIDER=openai  -> OpenAIClient  (cần OPENAI_API_KEY)  — CHƯA CÀI
  LLM_PROVIDER=gemini  -> GeminiClient  (cần GEMINI_API_KEY)  — CHƯA CÀI

Định dạng trả về (giữ nguyên khi thay bằng LLM thật để frontend không phải sửa):
  guidance(ctx) -> {summary: str, actions: [str], sources: [{key, shortTitle, category, title, meta, section, excerpt}], quick_prompts: [str]}
  chat(question, ctx) -> {text: str, sources: [...]}
ctx = {model_name, positives: [{key, vi, prob}], is_no_finding}
"""
from __future__ import annotations

import os
import threading
import time

from . import knowledge
from ..config import LABELS_VI
from .retrieval import LLM_IN_REPORT, MIN_SCORE, SERVICE, hit_to_source


class LLMClient:
    name = "base"

    def guidance(self, ctx: dict) -> dict:
        raise NotImplementedError

    def chat(self, question: str, ctx: dict | None) -> dict:
        raise NotImplementedError

    def chat_stream(self, question: str, ctx: dict | None):
        """Mặc định: trả cả câu một lần (sự kiện 'done'). RagLLM ghi đè để chữ hiện dần."""
        r = self.chat(question, ctx)
        yield {"type": "done", "text": r["text"], "sources": r.get("sources", [])}


class MockLLM(LLMClient):
    name = "mock"

    def guidance(self, ctx):
        return knowledge.build_guidance(ctx)

    def chat(self, question, ctx):
        return knowledge.build_chat_reply(question, ctx)


def _clip(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


def _positives(ctx: dict | None) -> list[dict]:
    return sorted((ctx or {}).get("positives", []), key=lambda p: -p.get("prob", 0))


def _pos_text(ctx: dict | None) -> str:
    return ", ".join(f"{p.get('vi') or LABELS_VI.get(p['key'], p['key'])} ({p['key']}, {100 * p['prob']:.1f}%)"
                     for p in _positives(ctx))


_DISEASE_WORDS = [w.lower() for k, v in LABELS_VI.items() for w in (k.replace("_", " "), v)]


class RagLLM(LLMClient):
    """RAG thật: truy xuất bằng Retriever của RAG+LLM (e5-large + tiêu đề topic_section).

    - Chưa bật LLM: Báo cáo giữ nhận định/đề xuất viết sẵn, phần "Nguồn" là các đoạn truy xuất thật;
      Hỏi đáp trả về các đoạn tài liệu liên quan nhất.
    - Đã bật LLM (RAG_LLM_BACKEND): LLM viết câu trả lời chỉ dựa trên các đoạn truy xuất (prompt của RAG+LLM).
    - Kho tài liệu chưa nạp xong / lỗi: dùng tạm MockLLM và ghi chú rõ.
    """
    name = "rag"

    NO_FINDING_QUERY = "Ho kéo dài nhưng X-quang ngực bình thường thì cần làm gì"

    def __init__(self):
        SERVICE.start()
        threading.Thread(target=self._warm_cache, name="rag-warmup", daemon=True).start()

    @staticmethod
    def _disease_query(key: str, vi: str = "") -> str:
        return f"{LABELS_VI.get(key) or vi} ({key.replace('_', ' ')}): chẩn đoán và điều trị"

    def _warm_cache(self):
        """Truy vấn của phần đề xuất cố định theo 14 bệnh -> tính sẵn sau khi nạp xong để báo cáo hiện ngay."""
        while SERVICE.status in ("idle", "loading"):
            time.sleep(1)
        if not SERVICE.ready or not SERVICE.reranker:
            return
        t0 = time.time()
        try:
            for key in LABELS_VI:
                SERVICE.search(self._disease_query(key), 2)
            SERVICE.search(self.NO_FINDING_QUERY, 3)
            print(f"[rag] đã tính sẵn truy vấn đề xuất cho {len(LABELS_VI)} bệnh sau {time.time() - t0:.1f}s", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[rag] không tính sẵn được truy vấn đề xuất: {type(exc).__name__}: {exc}", flush=True)

    def _not_ready_note(self) -> str:
        if SERVICE.status in ("idle", "loading"):
            return "(Kho tài liệu RAG đang nạp — câu trả lời này tạm lấy từ tri thức viết sẵn.)"
        return f"(RAG chưa dùng được: {SERVICE.message} — câu trả lời này lấy từ tri thức viết sẵn.)"

    def guidance(self, ctx):
        base = knowledge.build_guidance(ctx)
        if not SERVICE.ready:
            return base
        pos = _positives(ctx)[:3]
        hits, seen = [], set()
        queries = [self._disease_query(p["key"], p.get("vi", "")) for p in pos] if pos else [self.NO_FINDING_QUERY]
        for q in queries:
            for h in SERVICE.search(q, 2 if pos else 3):
                if h["id"] not in seen:
                    seen.add(h["id"])
                    hits.append(h)
        base["sources"] = [hit_to_source(h) for h in hits]
        if LLM_IN_REPORT and SERVICE.llm_ready and pos:
            q = (f"Phim X-quang ngực được mô hình {ctx.get('model_name', 'AI')} gợi ý các dấu hiệu: {_pos_text(ctx)}. "
                 "Tóm tắt ngắn ý nghĩa các dấu hiệu này và nêu các bước chẩn đoán, xử trí tiếp theo.")
            try:
                base["summary"] = SERVICE.generate(q, hits)
                base["actions"] = []
            except Exception as exc:  # noqa: BLE001 — LLM lỗi thì giữ nội dung viết sẵn
                base["summary"] += f"\n(LLM lỗi: {type(exc).__name__}; đang hiển thị nội dung viết sẵn.)"
        return base

    _OFF_TOPIC = ("Không tìm thấy tài liệu phù hợp trong kho tri thức (14 bệnh phổi trên X-quang ngực "
                  "và các bệnh hô hấp liên quan). Hãy hỏi về triệu chứng, chẩn đoán hay điều trị các bệnh này.")

    def _prepare(self, question, ctx):
        """Truy xuất cho câu hỏi. Trả về (câu trả lời xong sẵn | None, hits, sources, câu hỏi gửi LLM)."""
        if not SERVICE.ready:
            reply = knowledge.build_chat_reply(question, ctx)
            reply["text"] = f"{reply['text']}\n\n{self._not_ready_note()}"
            return reply, [], [], None
        SERVICE.ensure_llm()
        query = question
        if _positives(ctx) and not any(w in question.lower() for w in _DISEASE_WORDS):
            query = f"{question} {', '.join(p.get('vi') or LABELS_VI.get(p['key'], p['key']) for p in _positives(ctx)[:3])}"
        # chặn câu ngoài phạm vi bằng điểm dense trước, khỏi tốn thời gian chạy reranker
        hits = SERVICE.search(query) if SERVICE.dense_top(query) >= MIN_SCORE else []
        if not hits:
            return {"text": self._OFF_TOPIC, "sources": []}, [], [], None
        sources = [hit_to_source(h) for h in hits]
        q = question if not _positives(ctx) else (
            f"{question}\n(Bối cảnh: mô hình {ctx.get('model_name', 'AI')} gợi ý trên phim X-quang: {_pos_text(ctx)}.)")
        return None, hits, sources, q

    @staticmethod
    def _extracts(sources, note):
        lines = [note]
        for i, s in enumerate(sources[:3], 1):
            lines.append(f"\n[{i}] {s['title']}\n{_clip(s['excerpt'], 320)}")
        return "\n".join(lines)

    def _no_llm_note(self):
        if SERVICE.llm_status == "loading":
            return "LLM đang nạp — tạm thời đây là các đoạn tài liệu liên quan nhất (bấm nguồn để xem đầy đủ):"
        if SERVICE.llm_status == "error":
            return f"Chưa dùng được LLM ({SERVICE.llm_message}) — đây là các đoạn tài liệu liên quan nhất:"
        return "Chưa bật LLM — đây là các đoạn tài liệu liên quan nhất (trích nguyên văn, bấm nguồn để xem đầy đủ):"

    def chat(self, question, ctx):
        done, hits, sources, q = self._prepare(question, ctx)
        if done:
            return done
        if SERVICE.llm_ready:
            try:
                return {"text": SERVICE.generate(q, hits), "sources": sources}
            except Exception as exc:  # noqa: BLE001
                return {"text": self._extracts(sources, f"(LLM lỗi: {type(exc).__name__} — dưới đây là các đoạn tài liệu truy xuất được.)"),
                        "sources": sources}
        return {"text": self._extracts(sources, self._no_llm_note()), "sources": sources}

    def chat_stream(self, question, ctx):
        """Như chat() nhưng trả từng sự kiện: sources -> delta (từng đoạn chữ) -> done (câu đã làm sạch)."""
        done, hits, sources, q = self._prepare(question, ctx)
        if done:
            yield {"type": "done", "text": done["text"], "sources": done.get("sources", [])}
            return
        if not SERVICE.llm_ready:
            yield {"type": "done", "text": self._extracts(sources, self._no_llm_note()), "sources": sources}
            return
        yield {"type": "sources", "sources": sources, "llm": SERVICE.llm_message or "LLM"}
        parts = []
        try:
            for piece in SERVICE.stream(q, hits):
                parts.append(piece)
                yield {"type": "delta", "text": piece}
        except Exception as exc:  # noqa: BLE001
            note = f"(LLM lỗi giữa chừng: {type(exc).__name__} — dưới đây là các đoạn tài liệu truy xuất được.)"
            text = ("".join(parts).strip() + "\n\n" if parts else "") + self._extracts(sources, note)
            yield {"type": "done", "text": text, "sources": sources}
            return
        yield {"type": "done", "text": SERVICE.finalize("".join(parts)), "sources": sources}


class _NotImplementedLLM(LLMClient):
    """Khung cho LLM thật. Các bước cần làm khi tích hợp:
      1. Retriever: chia tài liệu y khoa (phác đồ BYT, ATS/IDSA, BTS, Fleischner...) thành đoạn, tạo embedding,
         lưu vào vector store (FAISS / Chroma); truy vấn bằng tên bệnh dương tính + câu hỏi.
      2. Prompt: đưa kết quả mô hình (bệnh, xác suất, ngưỡng) + các đoạn truy xuất; yêu cầu trả lời tiếng Việt,
         chỉ dựa trên nguồn, trích dẫn theo key nguồn, nhắc đây là công cụ hỗ trợ.
      3. Trả về đúng định dạng ở đầu file (sources lấy từ các đoạn đã truy xuất).
    """
    env_key = ""

    def __init__(self):
        if not os.environ.get(self.env_key):
            raise RuntimeError(f"Thiếu biến môi trường {self.env_key} cho {self.name}")

    def guidance(self, ctx):
        raise NotImplementedError(f"{self.name}: chưa tích hợp — xem docstring _NotImplementedLLM")

    def chat(self, question, ctx):
        raise NotImplementedError(f"{self.name}: chưa tích hợp — xem docstring _NotImplementedLLM")


class OpenAIClient(_NotImplementedLLM):
    name = "openai"
    env_key = "OPENAI_API_KEY"


class GeminiClient(_NotImplementedLLM):
    name = "gemini"
    env_key = "GEMINI_API_KEY"


_PROVIDERS = {"rag": RagLLM, "mock": MockLLM, "openai": OpenAIClient, "gemini": GeminiClient}
_instance: LLMClient | None = None


def get_llm() -> LLMClient:
    global _instance
    if _instance is None:
        provider = os.environ.get("LLM_PROVIDER", "rag").lower()
        cls = _PROVIDERS.get(provider)
        if cls is None:
            raise RuntimeError(f"LLM_PROVIDER không hợp lệ: {provider} (chọn: {', '.join(_PROVIDERS)})")
        _instance = cls()
    return _instance
