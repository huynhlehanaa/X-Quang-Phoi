"""RAG thật cho web: dùng lại lõi trong thư mục RAG+LLM/ (rag/core.py) của dự án.

Bước 1 — TRUY XUẤT (đã bật), theo cấu hình đã chốt ở notebook 04-so-sanh-llm-v2 (bản 2):
    dense multilingual-e5-large + tiêu đề "topic_section" lấy 30 ứng viên -> xếp lại bằng BAAI/bge-reranker-v2-m3
    -> giữ top-7 (recall 0.968 so với 0.923 của dense top-5 bản 1), trên corpus data/medical_rag_dataset_v3_1.csv.
    Chạy trên CPU; vector của corpus được lưu đệm ở RAG+LLM/.cache/ (lần đầu ~vài phút, sau đó vài giây).
    Quay về bản 1 (dense top-5, không rerank):  set RAG_RERANK_MODEL=none  &  set RAG_TOP_K=5

Bước 2 — LLM (tùy chọn). Model đã chọn ở notebook 04 v2: Qwen2.5-7B-Instruct. Chạy cục bộ qua Ollama
(tự chia GPU/CPU nên chạy được trên GPU 4 GB, không phụ thuộc API ngoài khi demo):
        ollama pull qwen2.5:7b
        set RAG_LLM_BACKEND=ollama      (RAG_LLM_MODEL mặc định qwen2.5:7b, OLLAMA_HOST mặc định http://127.0.0.1:11434)
    Các backend khác của RAG+LLM/rag/core.py, ví dụ
        set RAG_LLM_BACKEND=gemini      &  set RAG_LLM_MODEL=gemini-2.5-flash     (cần GEMINI_API_KEY / GOOGLE_API_KEY)
        set RAG_LLM_BACKEND=hf          &  set RAG_LLM_MODEL=Qwen/Qwen2.5-7B-Instruct   (cần PyTorch bản CUDA + GPU)
        set RAG_LLM_BACKEND=anthropic   &  set RAG_LLM_MODEL=claude-sonnet-5-5   (cần ANTHROPIC_API_KEY)
    Mặc định RAG_LLM_BACKEND=none: chỉ truy xuất, trả về các đoạn tài liệu liên quan nhất kèm nguồn.

    Khi bật LLM, web dùng prompt SYS_NEW và hàm clean() của notebook v2 (RAG_PROMPT=old để dùng prompt bản 1).

Biến môi trường khác: PNEUMOAI_RAG_DIR (mặc định <dự án>/RAG+LLM), RAG_EMB_MODEL, RAG_TOP_K, RAG_MIN_SCORE,
RAG_RERANK_MODEL, RAG_CAND_K, RAG_RERANK_DEVICE (auto | cpu | cuda), RAG_MAX_NEW_TOKENS.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import urllib.error
import urllib.request
import os
import re
import threading
import time
from pathlib import Path

from ..config import PROJECT_DIR

log = logging.getLogger("pneumoai.rag")

RAG_DIR = Path(os.environ.get("PNEUMOAI_RAG_DIR", PROJECT_DIR / "RAG+LLM"))
CORPUS_CSV = RAG_DIR / "data" / "medical_rag_dataset_v3_1.csv"
CORE_PY = RAG_DIR / "rag" / "core.py"
CACHE_DIR = RAG_DIR / ".cache"
EMB_MODEL = os.environ.get("RAG_EMB_MODEL", "intfloat/multilingual-e5-large")
HEADER = "topic_section"
RERANK_MODEL = os.environ.get("RAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3").strip()
if RERANK_MODEL.lower() in ("", "none", "off", "0"):
    RERANK_MODEL = None
CAND_K = int(os.environ.get("RAG_CAND_K", "30"))
# Thiết bị cho reranker: tự dùng GPU nếu PyTorch là bản CUDA (trên CPU 30 ứng viên mất ~18 s/câu, GPU < 1 s)
RERANK_DEVICE = os.environ.get("RAG_RERANK_DEVICE", "auto").strip().lower()      # số ứng viên dense đưa vào reranker (notebook v2)
TOP_K = int(os.environ.get("RAG_TOP_K", "7" if RERANK_MODEL else "5"))
# Điểm tương đồng (cosine e5) của đoạn tốt nhất dưới ngưỡng này -> coi là ngoài phạm vi kho tài liệu.
# Luôn tính trên điểm dense (không phải điểm reranker) nên không phụ thuộc việc bật/tắt rerank.
# Hiệu chỉnh trên 161 câu của 2 bộ đánh giá (thấp nhất 0.831) và câu ngoài lề (thời tiết, nấu ăn, chào hỏi: <= 0.814).
MIN_SCORE = float(os.environ.get("RAG_MIN_SCORE", "0.82"))
LLM_BACKEND = os.environ.get("RAG_LLM_BACKEND", "none").strip().lower()
LLM_MODEL = os.environ.get("RAG_LLM_MODEL", "").strip() or {
    "ollama": "qwen2.5:7b", "hf": "Qwen/Qwen2.5-7B-Instruct", "gemini": "gemini-2.5-flash",
    "anthropic": "claude-sonnet-5-5"}.get(LLM_BACKEND)
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").strip().rstrip("/")
if not OLLAMA_HOST.startswith("http"):
    OLLAMA_HOST = "http://" + OLLAMA_HOST.replace("0.0.0.0", "127.0.0.1")
# Báo cáo (phần đề xuất sau khi phân tích ảnh) mặc định KHÔNG gọi LLM để kết quả hiện ngay; LLM dùng ở Hỏi đáp.
LLM_IN_REPORT = os.environ.get("RAG_LLM_IN_REPORT", "0").strip().lower() in ("1", "true", "yes")
PROMPT_VERSION = os.environ.get("RAG_PROMPT", "new").strip().lower()      # new (v2) | old (v1)
MAX_NEW_TOKENS = int(os.environ.get("RAG_MAX_NEW_TOKENS", "600" if PROMPT_VERSION != "old" else "350"))

REFUSAL = "Tài liệu không đủ thông tin để trả lời."
# Chép nguyên văn từ notebook 04-so-sanh-llm-v2 (ô 12)
SYS_NEW = (
    "Bạn là trợ lý y khoa, trả lời bằng tiếng Việt. CHỈ dùng thông tin trong NGỮ CẢNH, không thêm kiến thức ngoài.\n"
    "Cách làm:\n"
    "1. Xác định bệnh và khía cạnh được hỏi. Bỏ qua đoạn nói về bệnh khác hoặc khía cạnh khác.\n"
    "2. Đọc HẾT các đoạn liên quan và đưa vào MỌI ý trả lời được câu hỏi, gồm cả ngoại lệ (ví dụ có người không có triệu chứng), "
    "dấu hiệu cần cấp cứu, tiêu chuẩn hoặc con số quan trọng.\n"
    "3. Câu định nghĩa: nêu bản chất và cơ chế. Câu phân biệt: so sánh hai bên theo cùng tiêu chí. "
    "Câu điều trị, phòng ngừa, triệu chứng: liệt kê theo nhóm, không bỏ nhóm nào.\n"
    "4. Không lặp ý, không mở bài, không kết luận thừa.\n"
    "Nếu ngữ cảnh chỉ trả lời được một phần, hãy trả lời phần đó. "
    f"Chỉ khi ngữ cảnh hoàn toàn không trả lời được, hãy trả lời đúng một câu: \"{REFUSAL}\""
)


def clean(a: str) -> str:
    """Notebook v2: bỏ câu từ chối bị chèn vào cuối một câu trả lời đã có nội dung."""
    core = "Tài liệu không đủ thông tin"
    i = a.find(core)
    return a[:i].strip() if i > 100 else a.strip()

# Nhãn tiếng Việt cho mã mục (section) của corpus — so khớp tiền tố dài nhất
_SECTION_VI = {
    "chan_doan_phan_biet": "Chẩn đoán phân biệt", "cdpb": "Chẩn đoán phân biệt", "chan_doan": "Chẩn đoán",
    "dieu_tri": "Điều trị", "trieu_chung": "Triệu chứng", "nguyen_nhan": "Nguyên nhân", "can_nguyen": "Căn nguyên",
    "dinh_nghia": "Định nghĩa", "tong_quan": "Tổng quan", "dai_cuong": "Đại cương", "phan_loai": "Phân loại",
    "bien_chung": "Biến chứng", "phong_benh": "Phòng bệnh", "phong_ngua": "Phòng ngừa", "du_phong": "Dự phòng",
    "tien_luong": "Tiên lượng", "can_lam_sang": "Cận lâm sàng", "lam_sang": "Lâm sàng", "kham": "Khám",
    "xu_tri": "Xử trí", "xquang": "X-quang", "yeu_to_nguy_co": "Yếu tố nguy cơ", "theo_doi": "Theo dõi",
    "khang_sinh": "Kháng sinh", "dich_te": "Dịch tễ", "cap_cuu": "Cấp cứu", "dan_luu": "Dẫn lưu",
    "muc_do": "Mức độ", "khai_thac": "Khai thác bệnh sử", "sinh_thiet": "Sinh thiết", "hinh_anh": "Hình ảnh",
}
_SECTION_KEYS = sorted(_SECTION_VI, key=len, reverse=True)


def section_vi(section: str) -> str:
    s = str(section)
    for k in _SECTION_KEYS:
        if s == k or s.startswith(k + "_"):
            return _SECTION_VI[k]
    return "Tài liệu"


def sentence_case(text: str) -> str:
    """Corpus đã chuyển chữ thường -> viết hoa chữ đầu câu cho dễ đọc."""
    text = str(text).strip()
    return re.sub(r"(^|[.!?:]\s+|\n\s*)([a-zà-ỹđ])", lambda m: m.group(1) + m.group(2).upper(), text)


class OllamaGenerator:
    """Gọi Qwen2.5-7B (hoặc model khác) qua Ollama: cùng prompt, greedy (temperature 0) như notebook v2."""

    def __init__(self, model: str, system: str, build_prompt, max_new_tokens: int, host: str = OLLAMA_HOST):
        self.model, self.system, self.build_prompt = model, system, build_prompt
        self.max_new_tokens, self.host = max_new_tokens, host

    def _post(self, path: str, body: dict, timeout: float):
        req = urllib.request.Request(self.host + path, json.dumps(body).encode("utf-8"),
                                     {"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=timeout)

    def check(self):
        """Ollama đang chạy và đã tải model chưa -> lỗi kèm hướng dẫn nếu chưa."""
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=3) as r:
                names = [m.get("name", "") for m in json.load(r).get("models", [])]
        except (urllib.error.URLError, OSError) as exc:
            raise RuntimeError(f"không kết nối được Ollama tại {self.host} — hãy mở Ollama ({exc.__class__.__name__})") from None
        want = self.model if ":" in self.model else self.model + ":latest"
        if want not in names:
            raise RuntimeError(f"Ollama chưa có model {self.model} — chạy: ollama pull {self.model}")

    def warm_up(self):
        """Nạp model vào bộ nhớ sẵn (lần đầu mất vài chục giây) và giữ 60 phút."""
        with self._post("/api/generate", {"model": self.model, "prompt": "", "keep_alive": "60m"}, timeout=600) as r:
            r.read()

    def _body(self, question: str, contexts: list[str], stream: bool) -> dict:
        return {
            "model": self.model, "stream": stream, "keep_alive": "60m",
            "messages": [{"role": "system", "content": self.system},
                         {"role": "user", "content": self.build_prompt(question, contexts)}],
            "options": {"temperature": 0, "num_predict": self.max_new_tokens, "num_ctx": 4096},
        }

    def generate(self, question: str, contexts: list[str]) -> str:
        with self._post("/api/chat", self._body(question, contexts, False), timeout=600) as r:
            return json.load(r)["message"]["content"].strip()

    def stream(self, question: str, contexts: list[str]):
        with self._post("/api/chat", self._body(question, contexts, True), timeout=600) as r:
            for line in r:
                if not line.strip():
                    continue
                d = json.loads(line)
                if d.get("error"):
                    raise RuntimeError(d["error"])
                piece = d.get("message", {}).get("content", "")
                if piece:
                    yield piece
                if d.get("done"):
                    break


def _load_core():
    spec = importlib.util.spec_from_file_location("pbl6_rag_core", CORE_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RagService:
    """Nạp Retriever (và Generator nếu bật LLM) trong luồng nền để không chặn việc khởi động web."""

    def __init__(self):
        self.status = "idle"         # idle | loading | ready | missing | error
        self.message = ""
        self.retriever = None
        self.generator = None
        self.reranker = None
        self.rerank_status = "off" if not RERANK_MODEL else "idle"   # off | idle | ready | error
        self.rerank_device = None
        self.core = None
        self.llm_status = "off" if LLM_BACKEND == "none" else "idle"   # off | idle | loading | ready | error
        self._llm_checked = 0.0
        self.llm_message = ""
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, int], list[dict]] = {}   # truy vấn lặp lại (vd. truy vấn theo bệnh ở phần đề xuất) -> trả ngay

    # ---------------- nạp ----------------
    def start(self):
        with self._lock:
            if self.status != "idle":
                return
            self.status = "loading"
        threading.Thread(target=self._load, name="rag-loader", daemon=True).start()

    def _load(self):
        missing = [str(p) for p in (CORE_PY, CORPUS_CSV) if not p.exists()]
        if missing:
            self.status, self.message = "missing", "Không tìm thấy: " + ", ".join(missing)
            log.warning("[rag] %s", self.message)
            return
        try:
            t0 = time.time()
            self.core = _load_core()
            self.retriever = self.core.Retriever(str(CORPUS_CSV), EMB_MODEL, HEADER, cache_dir=str(CACHE_DIR), device="cpu")
            if RERANK_MODEL:
                try:
                    from sentence_transformers import CrossEncoder
                    import torch
                    dev = RERANK_DEVICE if RERANK_DEVICE != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
                    self.reranker = CrossEncoder(RERANK_MODEL, device=dev, max_length=1024,
                                                 model_kwargs={"torch_dtype": torch.float16} if dev == "cuda" else None)
                    self.rerank_device = dev
                    self.rerank_status = "ready"
                except Exception as exc:  # noqa: BLE001
                    self.rerank_status = "error"
                    print(f"[rag] LỖI khi nạp reranker {RERANK_MODEL}: {type(exc).__name__}: {exc} -> chỉ dùng dense", flush=True)
            self.status = "ready"
            mode = f"dense {CAND_K} → {RERANK_MODEL.split('/')[-1]} ({self.rerank_device})" if self.reranker else "dense"
            self.message = (f"{len(self.retriever.texts)} đoạn tài liệu · {EMB_MODEL.split('/')[-1]} + tiêu đề {HEADER}"
                            f" · {mode} · top-{TOP_K}")
            print(f"[rag] retriever sẵn sàng sau {time.time() - t0:.1f}s ({self.message})", flush=True)
        except Exception as exc:  # noqa: BLE001
            self.status, self.message = "error", f"{type(exc).__name__}: {exc}"
            log.exception("[rag] lỗi khi nạp retriever")
            print(f"[rag] LỖI khi nạp retriever: {self.message}", flush=True)
            return
        if LLM_BACKEND == "ollama":
            self._connect_ollama()
        elif LLM_BACKEND != "none":
            try:
                key = None
                if LLM_BACKEND == "gemini":
                    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
                if PROMPT_VERSION != "old":
                    # Generator của core.py đọc biến toàn cục SYSTEM_PROMPT lúc sinh -> thay bằng prompt bản 2
                    self.core.SYSTEM_PROMPT = SYS_NEW
                self.generator = self.core.Generator(LLM_BACKEND, LLM_MODEL, api_key=key, max_new_tokens=MAX_NEW_TOKENS)
                self.llm_status, self.llm_message = "ready", LLM_MODEL
                print(f"[rag] LLM sẵn sàng: {LLM_BACKEND} / {LLM_MODEL}", flush=True)
            except Exception as exc:  # noqa: BLE001
                self.llm_status, self.llm_message = "error", f"{type(exc).__name__}: {exc}"
                print(f"[rag] LỖI khi nạp LLM ({LLM_BACKEND}): {self.llm_message} -> chỉ dùng truy xuất", flush=True)

    def _connect_ollama(self):
        self._llm_checked = time.time()
        system = SYS_NEW if PROMPT_VERSION != "old" else self.core.SYSTEM_PROMPT
        gen = OllamaGenerator(LLM_MODEL, system, self.core.build_prompt, MAX_NEW_TOKENS)
        try:
            gen.check()
        except RuntimeError as exc:
            self.llm_status, self.llm_message = "error", str(exc)
            print(f"[rag] LLM chưa dùng được: {exc} -> tạm chỉ truy xuất (web sẽ thử kết nối lại)", flush=True)
            return
        self.llm_status, self.llm_message = "loading", f"đang nạp {LLM_MODEL} vào bộ nhớ"
        t0 = time.time()
        try:
            gen.warm_up()
        except Exception as exc:  # noqa: BLE001
            self.llm_status, self.llm_message = "error", f"{type(exc).__name__}: {exc}"
            print(f"[rag] LỖI khi nạp {LLM_MODEL} trong Ollama: {self.llm_message}", flush=True)
            return
        self.generator = gen
        self.llm_status, self.llm_message = "ready", f"{LLM_MODEL} (Ollama)"
        print(f"[rag] LLM sẵn sàng: Ollama / {LLM_MODEL} (nạp {time.time() - t0:.1f}s)", flush=True)

    def ensure_llm(self):
        """Ollama được mở sau web -> thử kết nối lại (tối đa mỗi 15 s một lần, chạy nền)."""
        if (LLM_BACKEND == "ollama" and self.ready and self.llm_status == "error"
                and time.time() - self._llm_checked > 15):
            self._llm_checked = time.time()
            threading.Thread(target=self._connect_ollama, name="ollama-connect", daemon=True).start()

    # ---------------- dùng ----------------
    @property
    def ready(self) -> bool:
        return self.status == "ready"

    @property
    def llm_ready(self) -> bool:
        return self.llm_status == "ready" and self.generator is not None

    def search(self, query: str, k: int = TOP_K) -> list[dict]:
        """Dense lấy CAND_K ứng viên rồi reranker xếp lại (như notebook v2). Mỗi kết quả giữ 'score' là điểm
        dense (dùng cho ngưỡng MIN_SCORE và hiển thị) và thêm 'rerank' nếu có reranker."""
        if not self.reranker:
            return self.retriever.search(query, k)
        key = (query.strip(), k)
        if key in self._cache:
            return [dict(h) for h in self._cache[key]]
        cand = self.retriever.search(query, max(CAND_K, k))
        scores = self.reranker.predict([(query, h["text"]) for h in cand], batch_size=8, show_progress_bar=False)
        for h, sc in zip(cand, scores):
            h["rerank"] = float(sc)
        cand.sort(key=lambda h: -h["rerank"])
        if len(self._cache) > 512:
            self._cache.clear()
        self._cache[key] = cand[:k]
        return [dict(h) for h in cand[:k]]

    def dense_top(self, query: str) -> float:
        """Điểm dense (cosine e5) của đoạn gần nhất — dùng cho ngưỡng MIN_SCORE, không gọi reranker."""
        hits = self.retriever.search(query, 1)
        return hits[0]["score"] if hits else 0.0

    def top_dense(self, hits: list[dict]) -> float:
        return max((h["score"] for h in hits), default=0.0)

    def generate(self, question: str, hits: list[dict]) -> str:
        out = self.generator.generate(question, [h["text"] for h in hits])
        return self.finalize(out)

    def finalize(self, text: str) -> str:
        return clean(text) if PROMPT_VERSION != "old" else text.strip()

    def stream(self, question: str, hits: list[dict]):
        """Sinh từng đoạn chữ (Ollama); backend khác không hỗ trợ -> trả cả câu một lần."""
        if hasattr(self.generator, "stream"):
            yield from self.generator.stream(question, [h["text"] for h in hits])
        else:
            yield self.generator.generate(question, [h["text"] for h in hits])

    @property
    def refusal(self) -> str:
        return REFUSAL

    def info(self) -> dict:
        return {
            "status": self.status, "message": self.message, "emb_model": EMB_MODEL, "top_k": TOP_K, "min_score": MIN_SCORE,
            "rerank_model": RERANK_MODEL, "rerank_status": self.rerank_status, "cand_k": CAND_K if RERANK_MODEL else None,
            "rerank_device": self.rerank_device,
            "prompt": PROMPT_VERSION,
            "llm_backend": LLM_BACKEND, "llm_model": LLM_MODEL if LLM_BACKEND != "none" else None,
            "llm_status": self.llm_status, "llm_message": self.llm_message,
            "llm_in_report": LLM_IN_REPORT,
        }


def hit_to_source(h: dict) -> dict:
    """Đổi một kết quả truy xuất sang định dạng nguồn mà frontend đang dùng (chip + cửa sổ trích đoạn)."""
    body = sentence_case(h["text"].split(". ", 2)[-1] if h["text"].count(". ") >= 2 else h["text"])
    sec = section_vi(h["section"])
    return {
        "key": str(h["id"]),
        "shortTitle": f"{h['topic']} · {sec}",
        "category": "Tài liệu RAG",
        "title": f"{h['topic']} — {sec}",
        "meta": f"Nguồn: {h['source']}" if h.get("source") else "",
        "section": f"Mã đoạn: {h['id']} · độ tương đồng {h['score']:.3f}"
                   + (f" · điểm rerank {h['rerank']:.3f}" if "rerank" in h else ""),
        "excerpt": body,
    }


SERVICE = RagService()
