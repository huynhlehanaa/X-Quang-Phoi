"""Demo hỏi đáp y khoa (RAG) về 14 bệnh phổi trên X-quang ngực.

Chạy:
  python app.py --backend none                                   # chỉ truy xuất (không cần LLM, chạy được trên CPU)
  python app.py --backend hf --model Qwen/Qwen2.5-7B-Instruct    # LLM chạy trên GPU (Colab T4)
  python app.py --backend gemini --model gemini-2.5-flash        # Gemini qua API (cần GOOGLE_API_KEY)
Thêm --share để có đường link công khai tạm thời (dùng trên Colab).
"""
import argparse
import os

import gradio as gr

from rag import RAG, Generator, Retriever

DISCLAIMER = ("⚠️ **Đây là sản phẩm của đồ án học tập, không phải lời khuyên y tế.** "
              "Thông tin chỉ nhằm mục đích tham khảo; hãy hỏi bác sĩ khi cần chẩn đoán hoặc điều trị.")
EXAMPLES = [
    "Xẹp phổi (atelectasis) là gì?",
    "Triệu chứng của tràn khí màng phổi là gì?",
    "Phân biệt viêm phổi mắc phải ở cộng đồng và ở bệnh viện?",
    "Phù phổi được điều trị như thế nào?",
    "Có thể phòng ngừa khối u phổi không?",
]


def fmt_sources(hits):
    rows = ["| # | Chủ đề | Mục | Nguồn | Độ tương đồng | Mã chunk |", "|---|---|---|---|---|---|"]
    for i, h in enumerate(hits, 1):
        rows.append(f"| {i} | {h['topic']} | {h['section'].replace('_', ' ')} | {h['source'][:40]} | {h['score']:.3f} | `{h['id']}` |")
    detail = "\n\n".join(f"**[{i}] {h['topic']}** (`{h['id']}`)\n\n{h['text']}" for i, h in enumerate(hits, 1))
    return "\n".join(rows) + "\n\n<details><summary>Xem nội dung các đoạn truy xuất</summary>\n\n" + detail + "\n\n</details>"


def build_ui(rag):
    def run(question, k):
        question = (question or "").strip()
        if not question:
            return "Hãy nhập câu hỏi.", ""
        r = rag.ask(question, int(k))
        timing = f"\n\n_Truy xuất: {r['t_retrieve']:.2f}s · Sinh câu trả lời: {r['t_generate']:.1f}s_"
        return r["answer"] + timing, fmt_sources(r["hits"])

    with gr.Blocks(title="RAG y khoa – 14 bệnh phổi") as demo:
        gr.Markdown("# Hỏi đáp y khoa về 14 bệnh phổi trên X-quang (RAG + LLM)\n" + DISCLAIMER)
        with gr.Row():
            q = gr.Textbox(label="Câu hỏi (tiếng Việt)", lines=2, scale=4, placeholder="Ví dụ: Xẹp phổi là gì?")
            k = gr.Slider(1, 10, value=5, step=1, label="Số đoạn truy xuất (top-k)", scale=1)
        btn = gr.Button("Hỏi", variant="primary")
        gr.Examples(EXAMPLES, inputs=q)
        ans = gr.Markdown(label="Câu trả lời")
        src = gr.Markdown(label="Nguồn truy xuất")
        btn.click(run, [q, k], [ans, src])
        q.submit(run, [q, k], [ans, src])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="none", choices=["none", "hf", "gemini", "anthropic"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--corpus", default="data/medical_rag_dataset_v3_1.csv")
    ap.add_argument("--emb-model", default="intfloat/multilingual-e5-large")
    ap.add_argument("--header", default="topic_section", choices=["none", "topic", "topic_section"])
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    default_models = {"hf": "Qwen/Qwen2.5-7B-Instruct", "gemini": "gemini-2.5-flash", "anthropic": "claude-sonnet-5-5"}
    model = a.model or default_models.get(a.backend)
    print("Đang nạp retriever…")
    ret = Retriever(a.corpus, a.emb_model, a.header)
    print("Đang nạp LLM…" if a.backend != "none" else "Chế độ chỉ truy xuất.")
    gen = Generator(a.backend, model)
    build_ui(RAG(ret, gen)).launch(share=a.share)


if __name__ == "__main__":
    main()
