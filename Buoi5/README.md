# Buổi 5: Đề xuất hướng cải thiện mô hình (BTTH2, CIFAR-10)

Notebook: [01_de_xuat_cai_thien_mo_hinh.ipynb](01_de_xuat_cai_thien_mo_hinh.ipynb) (chạy trên GPU Tesla T4 của Google Colab)

## Đề bài
Hoàn thiện BTTH2: phân loại ảnh CIFAR-10 bằng Multi-Layer Perceptron (MLP) của Bài 1, phân tích kết quả và đề xuất hướng cải thiện mô hình.

## Cấu trúc phần làm thêm (Phần D)
| Mục | Nội dung |
|---|---|
| D0 | Phân tích MLP của Bài 1 (xây từ nơ-ron Perceptron, Buổi 3 slide 27–30): 4.810 tham số, test 96,7% trên chữ số 8×8 |
| D1 | Chẩn đoán MLP trên CIFAR-10: underfitting do làm phẳng ảnh, mất cấu trúc không gian |
| D2 | Ba hướng cải thiện kèm nguồn slide: Convolutional Neural Network – CNN (Buổi 5 slide 6); data augmentation + Dropout (Buổi 3); transfer learning (Buổi 5 slide 14–17) |
| Nhật ký | Logic từng vòng thử nghiệm: CNN 20 epoch → thêm augmentation + Dropout 40 epoch → so sánh công bằng → thiết kế lại |
| D3 | Thí nghiệm bóc tách (ablation) A–D với early stopping |
| D4 | Thử Vision Transformer (ViT) |
| D5 | Transfer learning với MobileNetV2: feature extraction và fine-tuning |
| D6 | Bảng tổng hợp và kết luận |
| D7 | Góc nhìn AI engineer: khi nào train từ đầu, khi nào transfer learning; tiêu chí chọn mô hình; đo thời gian dự đoán |
| D8 | Kiểm chứng: test trên toàn bộ 10.000 ảnh, lặp 4 seed, ảnh test thật kèm dự đoán, ma trận nhầm lẫn |
| D9 | Mở rộng sang CIFAR-100 (100 lớp): kiểm tra 4 giả thuyết |
| D10 | Hạn chế, thảo luận và hướng nghiên cứu tiếp |

## Kết quả chính: CIFAR-10, test trên toàn bộ 10.000 ảnh test chính thức
| Mô hình | Tham số được huấn luyện | Test (trung bình ± độ lệch chuẩn, 4 lần chạy) |
|---|---|---|
| MLP baseline (đề gốc, 1 lần chạy) | 197.322 | 35,5% |
| A. CNN thuần | 282.250 | 58,1% ± 1,3% |
| B. CNN + augmentation | 282.250 | 65,8% ± 0,9% |
| C. CNN + Dropout | 282.250 | 61,0% ± 0,8% |
| D. CNN + augmentation + Dropout | 282.250 | 67,5% ± 1,0% |
| ViT + augmentation + Dropout | 141.898 | 51,9% ± 0,9% |
| **Transfer learning: feature extraction** (3 lần chạy) | 12.810 | **84,2% ± 0,2%** |
| Transfer learning: fine-tuning | 1.538.890 | 85,3% ± 1,3% |

Huấn luyện trên mẫu 8.000 ảnh train, 2.000 ảnh validation; mọi mô hình học từ đầu và transfer learning dùng early stopping.

## Mở rộng: CIFAR-100 (100 lớp, test 10.000 ảnh, 1 lần chạy)
| Mô hình | 8.000 ảnh train | 40.000 ảnh train |
|---|---|---|
| MLP baseline | 8,8% | — |
| CNN + augmentation + Dropout | 31,6% | 47,0% |
| Transfer learning: feature extraction | 58,9% | 64,1% |
| Transfer learning: fine-tuning | 58,6% | — |

## Kết luận
1. **Kiến trúc phù hợp với ảnh quan trọng hơn số tham số:** MLP → CNN tăng test từ khoảng 35% lên khoảng 58%.
2. **Augmentation là kỹ thuật chống học vẹt hiệu quả nhất** (+7,7 điểm), Dropout bổ trợ (+2,9 điểm); kết hợp cả hai đạt 67,5%.
3. **Không có số epoch cố định đúng:** early stopping tự chọn epoch tốt nhất khác nhau cho từng mô hình (12 đến 63).
4. **ViT học từ đầu với ít dữ liệu kém CNN** (51,9%), vì ít giả định cài sẵn về ảnh.
5. **Transfer learning tốt nhất (khoảng 84–85%).** Qua 4 lần chạy, fine-tuning không ổn định hơn feature extraction, nên **khuyến nghị feature extraction làm mặc định**.
6. **Mô hình tốt nhất vẫn yếu ở mèo (72%) và chó (76%);** kiểu nhầm nhiều nhất là chó → mèo.
7. **CIFAR-100 xác nhận cùng bức tranh:** thêm dữ liệu giúp CNN (+15,4 điểm) nhiều hơn transfer learning (+5,2 điểm).
8. **Đánh đổi khi triển khai:** transfer learning chính xác hơn nhưng dự đoán chậm hơn CNN nhỏ khoảng 3 lần.

## Hạn chế
- Chỉ dùng 10.000/50.000 ảnh train cho phần chính; CNN nhỏ; chưa tinh chỉnh siêu tham số; 4 seed (CIFAR-100: 1 seed).
- Transfer learning dùng ảnh phóng to 32 → 96 và không có augmentation.
- Chưa làm kiểm định thống kê chính thức; số liệu vòng 1–3 trong Nhật ký đến từ một lần chạy trước trên CPU.

Chi tiết thảo luận và hướng nghiên cứu tiếp ở mục D10 của notebook.

## Ghi chú
Phần D được soạn và chạy với sự hỗ trợ của Claude (AI); mọi số liệu lấy từ lần chạy thực tế trong notebook.
