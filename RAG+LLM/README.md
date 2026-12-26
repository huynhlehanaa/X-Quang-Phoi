# RAG + LLM hỏi đáp y khoa về 14 bệnh phổi trên X-quang ngực (PBL6)

Hệ thống hỏi đáp tiếng Việt về 14 nhóm bệnh/dấu hiệu trên X-quang ngực (Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumonia, Pneumothorax, Consolidation, Edema, Emphysema, Fibrosis, Pleural_Thickening, Hernia). Hệ thống **truy xuất** các đoạn tài liệu liên quan rồi để **LLM** trả lời chỉ dựa trên các đoạn đó, kèm nguồn trích dẫn.

> ⚠️ Đây là sản phẩm của đồ án học tập, **không phải lời khuyên y tế**.

## Kiến trúc

```
Câu hỏi ──► Embedding (multilingual-e5-large) ──► Top-k chunk ──► LLM (chỉ dùng ngữ cảnh) ──► Câu trả lời + nguồn
                 ▲
   191 chunk, mỗi chunk gắn tiêu đề "<chủ đề>. <mục>. <nội dung>"
```

- **Corpus:** `data/medical_rag_dataset_v3_1.csv` (191 chunk, 28 chủ đề; tài liệu tham khảo quốc tế đã dịch/tóm lược và hướng dẫn chẩn đoán điều trị bệnh hô hấp bằng tiếng Việt).
- **Truy xuất:** dense retrieval với `intfloat/multilingual-e5-large`. Việc gắn tiêu đề chủ đề/mục vào đầu chunk là cải tiến quan trọng nhất (xem kết quả).
- **Sinh câu trả lời:** LLM có thể chạy trực tiếp trên GPU (ví dụ Qwen2.5-7B-Instruct, 4-bit) hoặc gọi qua API (Gemini, Claude). Nếu ngữ cảnh không đủ, hệ thống phải từ chối trả lời.

## Cấu trúc thư mục

```
app.py                 # ứng dụng web demo (Gradio)
rag/core.py            # lõi RAG: Retriever, Generator, prompt
data/                  # corpus, bộ câu hỏi và nhãn chunk đúng (gold)
notebooks/             # 4 notebook Colab: đánh giá retrieval, so sánh embedding, end-to-end, so sánh LLM
results/               # kết quả đã chạy
demo_colab.ipynb       # chạy demo nhanh trên Google Colab
```

## Chạy demo

### Cách 1: Google Colab (khuyên dùng, không cần cài gì)
1. Mở `demo_colab.ipynb` trên Colab (`File ▸ Open notebook ▸ GitHub`, dán đường dẫn repo).
2. `Runtime ▸ Change runtime type ▸ T4 GPU`, rồi chạy lần lượt các ô. Ô cuối in ra đường link `https://...gradio.live` để mở demo.

### Cách 2: Chạy trên máy cá nhân
```bash
git clone https://github.com/<tên-tài-khoản>/pbl6-medical-rag.git
cd pbl6-medical-rag
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python app.py --backend none                                   # chỉ truy xuất, chạy được trên CPU
python app.py --backend gemini --model gemini-2.5-flash        # cần biến môi trường GOOGLE_API_KEY
python app.py --backend hf --model Qwen/Qwen2.5-7B-Instruct    # cần GPU NVIDIA (~8 GB VRAM)
```
Mở địa chỉ http://127.0.0.1:7860. Lần chạy đầu sẽ tải model embedding (~2 GB) và tạo cache vector trong `.cache/`.

## Kết quả đánh giá

Đánh giá gồm hai phần tách biệt (xem `notebooks/` và `results/`):

**1. Retrieval** (91 câu hỏi, nhãn là chunk đúng):

| Cấu hình | Hit@5 | MRR@10 |
|---|---|---|
| BM25 | 0.714 | 0.509 |
| bge-m3 (dense) | 0.912 | 0.795 |
| multilingual-e5-large (dense) | 0.912 | 0.795 |
| **e5-large + tiêu đề `topic_section`** | **0.978** | **0.919** |

Thêm tiêu đề ngữ cảnh cải thiện có ý nghĩa thống kê ở mọi model (bootstrap CI 95%). Hybrid BM25 + dense và reranker không cải thiện MRR so với dense thuần.

**2. End-to-end** (70 câu hỏi, đáp án chuẩn từ nguồn y khoa chính thống như Mayo Clinic, Cleveland Clinic, MSD Manual; chấm bằng LLM, cần được xác nhận bằng chấm tay):
với LLM Qwen2.5-7B, khi corpus phủ đầy đủ, RAG đạt nhãn "Đúng" ở khoảng 80% câu; ở 7 câu mà corpus không có thông tin, hệ thống từ chối đúng 6/7 câu. Kết quả so sánh nhiều LLM nằm trong `notebooks/04_so_sanh_llm.ipynb`.

## Hạn chế
- Corpus còn thiếu: phòng bệnh của 5 bệnh, Pleural_Thickening, thoát vị khe thực quản (corpus chỉ có thoát vị phổi).
- Bộ đánh giá nhỏ (91 và 70 câu); một số câu bổ sung được tạo từ chính chunk nên có thể dễ hơn thực tế.
- Nhãn end-to-end do LLM chấm; chưa thay thế được đánh giá của chuyên gia y khoa.

## Nguồn dữ liệu và bản quyền
Nội dung corpus và đáp án chuẩn được tóm lược/dịch từ các nguồn y khoa công khai (StatPearls, Cleveland Clinic, Healthline, Radiopaedia, Mayo Clinic, MSD Manual, hướng dẫn của Bộ Y tế…). Danh mục nguồn nằm trong `data/bo_cau_hoi_14_benh_phoi.xlsx`. Repo chỉ phục vụ mục đích học tập; hãy kiểm tra điều khoản bản quyền của từng nguồn trước khi công khai lại.
