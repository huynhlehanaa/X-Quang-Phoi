# PneumoAI — Web dự đoán bệnh phổi từ X-quang

Website phân loại 14 bệnh NIH ChestX-ray14 từ ảnh X-quang ngực bằng 3 mô hình, kèm phần đề xuất hướng điều trị (RAG + LLM).

| Mô hình | Framework | File mô hình | AUC-ROC macro | Ngưỡng dương tính |
|---|---|---|---|---|
| **EfficientNet-B0** bước 8 (B7-G16-ATTN): Aug + ES + Focal + MSA + AG-CNN, nhánh cục bộ MIL lưới 4×4 + attention | TensorFlow | `b7_agcnn_full.h5` | **0.8310** (test) | F1 tối ưu từng bệnh (validation) |
| **DenseNet121** + MGSCSE + LCD | PyTorch + timm | `best_model_densenet121/` | **0.7806** (test) | MCC tối ưu từng bệnh (validation) |
| **MBRANet**: ResNet50 + Contrast-Gated CA + Adaptive BiFPN + 4 nhánh CSRA + Weighted Decision Fusion | PyTorch | `best_mbranet_bifpn_contrast_gated_ca/` | **0.8151** (test; validation 0.8390) | 0.5 cho mọi bệnh |
| RAG + LLM | — | — | truy xuất: **đã bật** · LLM: chờ chọn | dùng lại `RAG+LLM/rag/core.py`: cấu hình bản 2 (notebook `04-so-sanh-llm-v2`): e5-large + tiêu đề `topic_section` lấy 30 ứng viên → rerank `bge-reranker-v2-m3` → top-7, 191 đoạn tài liệu; LLM bật bằng `RAG_LLM_BACKEND` (prompt `SYS_NEW`) |

## Cài đặt (Windows)

```powershell
cd d:\pbl6\EfficientnetB0-result\webapp
py -3.13 -m venv .venv          # TensorFlow chưa hỗ trợ Python 3.14
# Máy có GPU NVIDIA (reranker RAG chạy trên GPU, ~3 s/câu; trên CPU ~18 s/câu):
.venv\Scripts\python -m pip install torch==2.15.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132
# hoặc máy không có GPU:
# .venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r backend\requirements.txt
```

## Đặt file mô hình

Đặt 3 thư mục tải từ Kaggle Model **cạnh thư mục `webapp/`** (thư mục gốc dự án), giữ nguyên tên:

```
X-Quang Phoi/
  best_model_efficientnet/              b7_agcnn_full.h5 + efficientnet_b8_config.json
  best_model_densenet121/               best_model.pth
  best_mbranet_bifpn_contrast_gated_ca/ best_mbranet_bifpn_contrast_gated_ca.pth
  webapp/
```

- Thư mục chứa đúng một file `.pth` / `.pt` được nhận tự động (không cần đổi tên). Vẫn nhận các cách đặt cũ: `backend/weights/<mô hình>/`, file `.pth` ở gốc dự án, hoặc thư mục `torch.save` đã giải nén (có `data.pkl`).
- EfficientNet đọc `efficientnet_b8_config.json` cùng thư mục với `b7_agcnn_full.h5`: ngưỡng, trọng số heat map, ô ngoại lai, lưới 4×4; md5 của file `.h5` phải khớp file cấu hình, nếu không mô hình báo lỗi thay vì chạy sai.
- DenseNet121 dùng ngưỡng MCC của notebook; nếu đặt thêm `best_thresholds.npy` cạnh checkpoint thì dùng file đó.

## Chạy

```powershell
cd d:\pbl6\EfficientnetB0-result\webapp
.venv\Scripts\python -m uvicorn backend.app:app --port 8000
```

Mở http://localhost:8000 (không mở trực tiếp file `index.html`, vì trang cần gọi API).
Các mô hình nạp nền lúc khởi động (DenseNet121, MBRANet vài giây; EfficientNet khoảng 10–20 giây). Thiếu file nào thì server vẫn chạy, giao diện báo rõ file còn thiếu.
Đổi mô hình trên thanh "Kiến trúc mô hình" để so kết quả trên cùng một ảnh (kết quả từng mô hình được lưu lại, không chạy lại).

## Tiền xử lý & heat map (đúng như notebook)

| | EfficientNet-B0 | DenseNet121 | MBRANet |
|---|---|---|---|
| Ảnh vào | xám → 224×224, thang 0–255 | RGB → Resize(256) cạnh ngắn → CenterCrop 224 → chuẩn hoá ImageNet | RGB → Resize(256×256) → CenterCrop 224 → chuẩn hoá ImageNet |
| Heat map | tổ hợp phần toàn cục + phần cục bộ của logit gộp (cell 45) | Grad-CAM trên `denseblock4`, ảnh full-frame 224 | Grad-CAM trên đầu vào 4 nhánh CSRA, gộp theo \|trọng số WDF\| |
| "Vùng AG-CNN" | vùng lưới quyết định của 3 bệnh nghi nhất | — (nút bị ẩn) | — (nút bị ẩn) |

Heat map trả về cho 5 bệnh có xác suất cao nhất; bấm một dòng trong top 5 để đổi.

## Kiểm tra EfficientNet khớp với Kaggle

Đặt `pred_test_val_auc.npy`, `test_index.csv` vào `backend/weights/efficientnet/b7_agcnn_grid16_attn/`, rồi chạy với vài ảnh test NIH bản 224:

```powershell
.venv\Scripts\python -m scripts.verify_efficientnet --images D:\duong\dan\anh_test_224 --n 20
```

## API

| Endpoint | Mô tả |
|---|---|
| `GET /api/models` | danh sách mô hình (`efficientnet`, `densenet`, `mbranet`) + trạng thái (`ready`, `loading`, `missing_weights`, `error`), `auc_macro`, `auc_split`, `threshold_note` |
| `POST /api/predict` | multipart `file`, `model` → xác suất 14 bệnh, ngưỡng, heat map top 5; riêng EfficientNet có thêm `crops` và `grid`. 404 nếu mô hình lạ, 503 nếu chưa nạp / thiếu file |
| `POST /api/rag` | `{model_name, positives, is_no_finding}` → tóm tắt, hướng xử trí, nguồn |
| `POST /api/chat` | `{question, prediction}` → câu trả lời + nguồn |

## Bổ sung về sau

- **Mô hình mới**: TensorFlow → kế thừa `BaseChestModel` (xem `efficientnet_agcnn.py`); PyTorch → kế thừa `TorchChestModel` (xem `densenet_mgscse.py`, `mbranet.py`), rồi đăng ký trong `backend/models/registry.py` và thêm một nút `data-model` trong `frontend/index.html`.
- **RAG + LLM** (`backend/rag/retrieval.py`, `backend/rag/llm.py`, mặc định `LLM_PROVIDER=rag`):
  - Bước truy xuất đã chạy: kho tài liệu và Retriever lấy từ thư mục `RAG+LLM/` của dự án (nạp nền ~20 s; lần đầu tải e5-large ~2 GB và tạo cache `RAG+LLM/.cache/`).
    Theo cấu hình bản 2: dense lấy `RAG_CAND_K`=30 ứng viên, reranker `BAAI/bge-reranker-v2-m3` (lần đầu tải ~2.3 GB) xếp lại, giữ `RAG_TOP_K`=7.
    Reranker tự chạy trên GPU nếu PyTorch là bản CUDA (`RAG_RERANK_DEVICE=auto|cpu|cuda`); truy vấn của phần đề xuất cho 14 bệnh
    được tính sẵn ngay sau khi nạp (~55 s, chạy nền) nên báo cáo hiện nguồn ngay, câu hỏi tự do mất ~3 s (GPU).
    Quay về bản 1 (dense top-5): `set RAG_RERANK_MODEL=none` + `set RAG_TOP_K=5`.
    Hỏi đáp trả về các đoạn liên quan nhất kèm nguồn; câu hỏi ngoài phạm vi (điểm dense của đoạn tốt nhất < `RAG_MIN_SCORE`=0.82) bị từ chối.
    Báo cáo giữ nhận định/đề xuất viết sẵn, phần "Nguồn" là các đoạn truy xuất thật.
  - Bật LLM (model chọn ở `RAG+LLM/notebooks/04-so-sanh-llm-v2-1.ipynb`: Qwen2.5-7B; dùng prompt `SYS_NEW`, 600 token và hàm `clean()` của notebook v2, `RAG_PROMPT=old` để dùng prompt bản 1).
    **Cách dùng khi demo — Qwen2.5-7B chạy cục bộ qua Ollama** (không cần mạng/API key, Ollama tự chia GPU 4 GB + CPU):
    1. Cài Ollama (ollama.com). Nên đặt `OLLAMA_MODELS=D:\ollama\models` (biến môi trường người dùng) trước khi tải để model nằm ở ổ D.
    2. `ollama pull qwen2.5:7b` (~4.7 GB).
    3. Chạy web:
       ```
       set RAG_LLM_BACKEND=ollama
       .venv\Scripts\python -m uvicorn backend.app:app --port 8000
       ```
       (`RAG_LLM_MODEL` mặc định `qwen2.5:7b`, `OLLAMA_HOST` mặc định `http://127.0.0.1:11434`.)
    - LLM chỉ dùng ở tab **Hỏi đáp**, chữ hiện dần khi Qwen viết (`POST /api/chat/stream`, NDJSON). Phần **Báo cáo** vẫn hiện ngay
      với đề xuất viết sẵn + nguồn RAG (đặt `RAG_LLM_IN_REPORT=1` nếu muốn LLM viết cả phần nhận định — báo cáo sẽ chờ LLM).
    - Ollama chưa mở / chưa có model: badge hiện "LLM chưa sẵn sàng", hỏi đáp vẫn trả các đoạn tài liệu; web tự thử kết nối lại mỗi 15 s.
    - Nếu Qwen sinh quá chậm: `set RAG_RERANK_DEVICE=cpu` để nhường GPU cho Qwen (đổi lại rerank chậm hơn).
    Backend khác của `RAG+LLM/rag/core.py`, ví dụ trên Windows cmd:
    `set RAG_LLM_BACKEND=gemini` + `set RAG_LLM_MODEL=gemini-2.5-flash` (dùng `GEMINI_API_KEY`/`GOOGLE_API_KEY`), hoặc
    `set RAG_LLM_BACKEND=hf` + `set RAG_LLM_MODEL=Qwen/Qwen2.5-7B-Instruct` (cần PyTorch bản CUDA; GPU 4 GB không đủ cho 7B 4-bit).
  - `LLM_PROVIDER=mock`: quay lại tri thức viết sẵn trong `knowledge.py`.

> Công cụ hỗ trợ nghiên cứu, không thay thế chẩn đoán của bác sĩ.
