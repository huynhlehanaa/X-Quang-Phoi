# MBRANet trên NIH ChestX-ray14

Dự án thực nghiệm các biến thể MBRANet dùng FPN, BiFPN và Coordinate Attention để phân loại đa nhãn trên bộ dữ liệu X-quang ngực NIH ChestX-ray14.

## Bốn mô hình chính

| Mô hình | Notebook |
| --- | --- |
| MBRANet với FPN gốc | [fpn.ipynb](fpn.ipynb) |
| MBRANet với FPN và Contrast-Gated Coordinate Attention | [fpn_contrast_gated_ca.ipynb](fpn_contrast_gated_ca.ipynb) |
| MBRANet với BiFPN | [bifpn_from_fpn.ipynb](bifpn_from_fpn.ipynb) |
| MBRANet với BiFPN và Contrast-Gated Coordinate Attention | [bifpn_contrast_gated_ca_from_fpn.ipynb](bifpn_contrast_gated_ca_from_fpn.ipynb) |

Notebook [bifpn_adaptive_ca_from_fpn.ipynb](bifpn_adaptive_ca_from_fpn.ipynb) chứa thêm thử nghiệm Adaptive Coordinate Attention với BiFPN.

## Chạy trên Kaggle

1. Tải notebook mô hình lên Kaggle, bật GPU và gắn bộ dữ liệu [NIH Chest X-rays](https://www.kaggle.com/datasets/nih-chest-xrays/data) do NIH Clinical Center cung cấp. Kiểm tra `DATA_ROOT` trong ô cấu hình.
2. Đặt `RUN_MODE = "train"` để huấn luyện hoặc `RUN_MODE = "evaluate"` để đánh giá với checkpoint đã lưu. Xem `OUTPUT_ROOT` trong notebook để lấy kết quả từ `/kaggle/working`.
3. Gắn output các lần chạy vào notebook so sánh và chỉnh đường dẫn trong `RUNS` nếu cấu trúc thư mục khác. Dùng [compare_four_models.ipynb](compare_four_models.ipynb) để đối chiếu bốn mô hình hoặc [compare_four_models_saved_outputs.ipynb](compare_four_models_saved_outputs.ipynb) để dùng kết quả test đã lưu. Hai notebook xuất từ Kaggle có tên bắt đầu bằng `notebook` cũng được giữ lại.

Các notebook dùng PyTorch, torchvision, NumPy, pandas, Pillow, OpenCV, matplotlib, scikit-learn, SciPy và tqdm. Bộ dữ liệu và trọng số huấn luyện được gắn riêng khi chạy.

## Slide và sơ đồ

- Bài thuyết trình về mô hình gốc và các cải tiến gồm bản [PDF](MBRANet_thuyet_trinh_mo_hinh_goc_va_cai_tien.pdf) và bản [PowerPoint](MBRANet_thuyet_trinh_mo_hinh_goc_va_cai_tien.pptx).
- [Sơ đồ bốn mô hình](so_do_4_mo_hinh/so_do_4_mo_hinh.drawio) và [sơ đồ các khối cải tiến](so_do_khoi_cai_tien/so_do_khoi_cai_tien.drawio) có bản SVG trong cùng thư mục. Các khối riêng có bản XML trong [ma_drawio_4_khoi](ma_drawio_4_khoi).

## Thử nghiệm Posit trên CIFAR-10

[3.ipynb](3.ipynb) so sánh FP32 và Posit với CIFAR-ResNet-18. Để chạy bài kiểm tra C++ trong [posit_reference_check.cpp](posit_reference_check.cpp), lấy hai thư viện tham chiếu từ đúng commit và biên dịch bằng g++ trong PowerShell.

```powershell
git clone https://github.com/hpc-ulisboa/posit-neuralnet.git posit-neuralnet-reference
git -C posit-neuralnet-reference checkout --detach 7983b11c8e8cfb8c44891049721f08d53f81ea23
git clone https://github.com/gonced8/universal.git posit-universal-reference
git -C posit-universal-reference checkout --detach 47c4f9ba123c40d5a6cb52a067790e183847f31d
g++ -std=c++17 -O2 -pthread -include thread -DHL_THREADS=1 -DQUIRE_MODE=1 -Iposit-neuralnet-reference/include -Iposit-neuralnet-reference/examples/cifar10_cifarnet/include -Iposit-universal-reference/include posit_reference_check.cpp -o posit_reference_check.exe
.\posit_reference_check.exe posit-neuralnet-reference/examples/cifar10_cifarnet/dataset
```

Chương trình cần `data_batch_1.bin` và `test_batch.bin` trong thư mục dữ liệu được truyền vào.
