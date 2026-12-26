"""Lõi RAG: truy xuất (e5-large + tiêu đề ngữ cảnh) và sinh câu trả lời bằng LLM."""
import hashlib
import os
import re
import time

import numpy as np
import pandas as pd

REFUSAL = "Tài liệu không đủ thông tin để trả lời."

SYSTEM_PROMPT = (
    "Bạn là trợ lý y khoa trả lời bằng tiếng Việt, ngắn gọn và chính xác. "
    "CHỈ sử dụng thông tin trong phần NGỮ CẢNH. Không dùng kiến thức bên ngoài, không suy đoán. "
    "Chỉ viết bằng tiếng Việt (có thể kèm thuật ngữ tiếng Anh trong ngoặc). "
    f'Nếu ngữ cảnh không chứa thông tin để trả lời câu hỏi, hãy trả lời đúng một câu: "{REFUSAL}"'
)


def build_prompt(question, contexts):
    block = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    return f"NGỮ CẢNH:\n{block}\n\nCÂU HỎI: {question}\n\nTRẢ LỜI:"


class Retriever:
    """Dense retrieval. Mỗi chunk được gắn tiêu đề '<chủ đề>. <mục>. <nội dung>' trước khi embed."""

    def __init__(self, corpus_csv, emb_model="intfloat/multilingual-e5-large", header="topic_section",
                 cache_dir=".cache", device=None):
        from sentence_transformers import SentenceTransformer

        self.df = pd.read_csv(corpus_csv, encoding="utf-8-sig")
        self.header = header
        self.texts = [self._doc(i) for i in range(len(self.df))]
        self.emb_model_name = emb_model
        self.is_e5 = "e5" in emb_model.lower()
        self.model = SentenceTransformer(emb_model, device=device)
        self.model.max_seq_length = 512
        os.makedirs(cache_dir, exist_ok=True)
        key = hashlib.md5((emb_model + header + str(os.path.getsize(corpus_csv))).encode()).hexdigest()[:10]
        path = os.path.join(cache_dir, f"emb_{key}.npy")
        if os.path.exists(path):
            self.D = np.load(path)
        else:
            self.D = self.model.encode([("passage: " if self.is_e5 else "") + t for t in self.texts],
                                       batch_size=16, normalize_embeddings=True, show_progress_bar=False)
            np.save(path, self.D)

    def _doc(self, i):
        t = str(self.df["text_preprocessed_vietnamese"][i])
        if self.header == "topic":
            return f"{self.df['topic'][i]}. {t}"
        if self.header == "topic_section":
            return f"{self.df['topic'][i]}. {str(self.df['section'][i]).replace('_', ' ')}. {t}"
        return t

    def search(self, query, k=5):
        q = self.model.encode([("query: " if self.is_e5 else "") + query], normalize_embeddings=True,
                              show_progress_bar=False)
        s = (np.asarray(q) @ np.asarray(self.D).T)[0]
        order = np.argsort(-s)[:k]
        out = []
        for j in order:
            r = self.df.iloc[j]
            out.append(dict(id=r["id"], topic=r["topic"], section=str(r["section"]), source=str(r.get("source", "")),
                            score=float(s[j]), text=self.texts[j]))
        return out


class Generator:
    """backend: 'none' (chỉ truy xuất), 'hf' (chạy trên GPU), 'gemini', 'anthropic'."""

    def __init__(self, backend="none", model=None, load_4bit=True, api_key=None, max_new_tokens=350):
        self.backend, self.model_name, self.max_new_tokens = backend, model, max_new_tokens
        if backend == "none":
            return
        if backend == "hf":
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            self.tk = AutoTokenizer.from_pretrained(model)
            kw = dict(device_map="auto")
            if load_4bit and torch.cuda.is_available():
                kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
            else:
                kw["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
            self.m = AutoModelForCausalLM.from_pretrained(model, **kw).eval()
            self._torch = torch
        elif backend == "gemini":
            from google import genai

            self.cl = genai.Client(api_key=api_key or os.environ["GOOGLE_API_KEY"])
        elif backend == "anthropic":
            import anthropic

            self.cl = anthropic.Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])
        else:
            raise ValueError(f"backend không hợp lệ: {backend}")

    def generate(self, question, contexts):
        user = build_prompt(question, contexts)
        b = self.backend
        if b == "hf":
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
            x = self.tk.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
            x = {k: v.to(self.m.device) for k, v in x.items()}
            with self._torch.no_grad():
                out = self.m.generate(**x, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tk.eos_token_id or 0)
            txt = self.tk.decode(out[0][x["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            return re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
        if b == "gemini":
            from google.genai import types

            for attempt in range(4):
                try:
                    conf = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0,
                                                       max_output_tokens=1024,
                                                       thinking_config=types.ThinkingConfig(thinking_budget=0))
                    r = self.cl.models.generate_content(model=self.model_name, contents=user, config=conf)
                    return (r.text or "(Gemini không trả về nội dung, có thể do bộ lọc an toàn)").strip()
                except Exception as e:  # thử lại khi bị giới hạn tốc độ
                    if attempt == 3 or not any(k in repr(e) for k in ("429", "503", "RESOURCE_EXHAUSTED")):
                        raise
                    time.sleep(8 * (attempt + 1))
        if b == "anthropic":
            r = self.cl.messages.create(model=self.model_name, max_tokens=self.max_new_tokens, temperature=0,
                                        system=SYSTEM_PROMPT, messages=[{"role": "user", "content": user}])
            return "".join(x.text for x in r.content if getattr(x, "text", None)).strip()
        raise RuntimeError("backend 'none' không sinh câu trả lời")


class RAG:
    def __init__(self, retriever, generator):
        self.retriever, self.generator = retriever, generator

    def ask(self, question, k=5):
        t0 = time.time()
        hits = self.retriever.search(question, k)
        t1 = time.time()
        if self.generator.backend == "none":
            answer = "_(Chế độ chỉ truy xuất: chưa bật LLM. Xem các đoạn tài liệu liên quan bên dưới.)_"
        else:
            answer = self.generator.generate(question, [h["text"] for h in hits])
        return dict(answer=answer, hits=hits, t_retrieve=t1 - t0, t_generate=time.time() - t1)
