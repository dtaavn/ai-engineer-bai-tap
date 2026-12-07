# Báo cáo Bài thực hành Buổi 3 – Máy học bằng cách nào?

Học viên: Đào Tú Anh · Khóa AI Engineer (AIBK-01) · Môi trường: Google Colab (Python 3, TensorFlow/Keras)

| Bài | Notebook | Chủ đề |
|---|---|---|
| 1 | 01_mo_hinh_dau_tien.ipynb | Huấn luyện mạng nơ-ron đầu tiên, hàm kích hoạt |
| 2 | 02_duong_cong_va_qua_khop.ipynb | Đường cong huấn luyện, học quá khớp, Dừng sớm và Dropout |
| 3 | 03_thi_nghiem_sieu_tham_so.ipynb | Thí nghiệm learning_rate, thử thách Fashion-MNIST |

## Bài 1 – Mô hình AI đầu tiên
- Bài toán "qua môn hay không" có 200 sinh viên, 2 đặc trưng; chia 150 train / 50 validation. Mạng có 13 trọng số cần học.
- Trước khi học, mô hình đoán gần như ngẫu nhiên (đầu vào [4, 5] cho 0,07, tức "Trượt"). Sau khi học, cùng đầu vào cho 0,87 ("Đậu"). Val loss giảm từ 0,84 xuống 0,20 và val accuracy đạt 90%.
- Phần B (dữ liệu hình trăng khuyết, chia 70/30 = 210/90): so sánh `activation="linear"` và `"relu"`. Biểu đồ cho thấy `linear` chỉ tạo đường phân chia thẳng, còn `relu` tạo đường cong.
- **Giải thích:** ghép nhiều phép tính tuyến tính vẫn chỉ là một phép tính tuyến tính, nên thêm lớp không giúp được. ReLU có chỗ gấp khúc nên nhiều nơ-ron ghép lại uốn được đường phân chia theo hình dữ liệu.

## Bài 2 – Đường cong huấn luyện và học quá khớp
- Mô hình gốc: train accuracy 98% nhưng validation chỉ 80% (học vẹt).
- Ba "bệnh nhân" được chẩn đoán đúng: A học vẹt (train giảm, validation đi lên), B chưa nắm quy luật, C khớp tốt.
- Val loss thấp nhất tại epoch 13 (0,39), sau đó mô hình bắt đầu học vẹt. Dừng sớm tự dừng ở epoch 33 thay vì 200.

| Cách làm | Số epoch | Val loss | Val accuracy |
|---|---|---|---|
| Gốc | 200 | 1,80 | 0,80 |
| Dừng sớm | 33 | 0,39 | 0,78 |
| Dropout (2 lớp, tắt 50%) | 200 | 0,60 | 0,82 |

- **Nhận xét:** Dừng sớm giảm val loss mạnh nhất (1,80 xuống 0,39) dù accuracy không tăng; Dropout cho accuracy cao nhất (0,82). Với dữ liệu nhỏ như vậy, chênh lệch accuracy vài điểm phần trăm chưa đủ để kết luận cách nào tốt hơn, nên nên nhìn cả val loss.

## Bài 3 – Thí nghiệm siêu tham số
**Thí nghiệm learning_rate (đổi một tham số, giữ nguyên các tham số khác):**

| learning_rate | Val loss | Val accuracy | Thời gian (giây) |
|---|---|---|---|
| 0,01 | 0,32 | 0,90 | 5,2 |
| 0,1 | 0,24 | 0,88 | 5,3 |
| 1 | 0,09 | 0,97 | 6,2 |

Dự đoán ban đầu của mình (lr 1 sẽ quá lớn và không ổn định) sai: trên bài toán nhỏ này lr 1 cho kết quả tốt nhất. "Lớn" hay "vừa" tùy từng mô hình và bài toán.

**Thử thách Fashion-MNIST (5 lượt):**

| Lượt | learning_rate | nơ-ron | epoch | batch | dropout | Train acc | Val acc |
|---|---|---|---|---|---|---|---|
| 1 | 0,001 | 128 | 15 | 32 | 0 | 0,920 | 0,818 |
| **2** | **0,003** | 128 | 15 | 32 | 0 | 0,918 | **0,832** |
| 3 | 0,003 | 128 | 30 | 32 | 0 | 0,949 | 0,817 |
| 4 | 0,003 | 128 | 30 | 32 | 0,2 | 0,929 | 0,830 |
| 5 | 0,003 | 256 | 15 | 32 | 0 | 0,933 | 0,815 |

- Tốt nhất là lượt 2 (val accuracy 83,2%). Chỉ tăng learning_rate từ 0,001 lên 0,003 đã giúp nhiều nhất; thêm epoch hay nơ-ron không giúp ở mức này.
- Train 0,918 và val 0,832 chênh nhau khoảng 0,086: mô hình hơi học quá khớp nhưng chưa nặng (lượt 3 có train 0,949 nhưng val giảm còn 0,817).
- Lưu ý: chọn tham số dựa vào validation nhiều lần làm điểm validation hơi lạc quan.

## Bài học
1. Nhìn đường cong train/validation để biết mô hình học vẹt, chưa khớp hay khớp tốt.
2. Mỗi lần chỉ đổi một tham số mới biết tham số nào gây ra thay đổi.
3. Tham số "tốt" phụ thuộc bài toán, nên phải thử chứ không áp một con số cố định.
