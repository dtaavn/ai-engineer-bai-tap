# Báo cáo Bài thực hành 1 – Khóa AI Engineer (AIBK-01)

**Học viên:** Đào Tú Anh  
**Môn:** Nền tảng AI hiện đại và thực chiến – Buổi 1: AI hiện đại, từ nguyên lý tới ứng dụng  
**Môi trường:** Google Colab (Python 3, CPU) – thư viện pandas 2.2.3, scikit-learn, transformers

## Tổng hợp kết quả

| Bài | Nội dung | Notebook | Kết quả tự kiểm tra |
|---|---|---|---|
| B1 | Cài đặt và sử dụng Pandas | [BTTH1_B1_M1.ipynb](Buoi1/BTTH1_B1_M1.ipynb) | ✅ 4/4 |
| B2 | Mô hình Machine Learning đầu tiên (KNN, bộ dữ liệu Iris) | [BTTH1_B2_M1.ipynb](Buoi1/BTTH1_B2_M1.ipynb) | ✅ 5/5 – Accuracy 1.0 |
| B3 | Dùng mô hình có sẵn trên Hugging Face (phân loại SMS spam) | [BTTH1_B3_M1.ipynb](Buoi1/BTTH1_B3_M1.ipynb) | ✅ Hoàn thành bài thực hành |

---

## Bài 1 – Cài đặt và sử dụng Pandas

**Mục tiêu:** cài thư viện, import, tạo DataFrame và phân tích dữ liệu cơ bản.

**Kết quả chính:** phiên bản Pandas 2.2.3; điểm trung bình 6.75, điểm cao nhất 9; lọc học viên đạt (≥ 5 điểm) còn An, Chi, Dũng. Bài thêm: điểm thấp nhất 4, sắp xếp giảm dần Chi → An → Dũng → Bình.

![Kết quả tự kiểm tra Bài 1](Buoi1/ketqua_B1.png)

## Bài 2 – Mô hình Machine Learning đầu tiên

**Mục tiêu:** đi trọn quy trình dữ liệu → chia tập → huấn luyện → dự đoán → đánh giá.

**Kết quả chính:** bộ Iris có 150 mẫu, 3 loài (setosa, versicolor, virginica). Chia 80/20 được 120 mẫu học và 30 mẫu kiểm tra. Mô hình KNN với k = 3 đạt accuracy 1.0 trên tập kiểm tra. Bài thêm: k = 5 cũng đạt accuracy 1.0.

![Dự đoán và accuracy Bài 2](Buoi1/ketqua_B2_accuracy.png)

![Kết quả tự kiểm tra Bài 2](Buoi1/ketqua_B2_tukiemtra.png)

## Bài 3 – Dùng mô hình AI có sẵn trên Hugging Face

**Mục tiêu:** tải mô hình pretrained `niru-nny/SMS_Spam_Detection` và phân loại tin nhắn spam / không spam.

**Kết quả chính:** tin "Congratulations! You won a free prize. Call now!" được gán LABEL_1 (spam) với score 0.932. Với danh sách tin nhắn: tin hẹn gặp được gán LABEL_0 (không spam, 1.0); tin "WIN CASH NOW!" được gán LABEL_1 (0.902); tin tự soạn "Free entry! Reply WIN now to get a $500 shopping voucher." được gán LABEL_1 (1.0).

![Dự đoán nhiều tin nhắn Bài 3](Buoi1/ketqua_B3_dudoan.png)

![Kết quả tự kiểm tra Bài 3](Buoi1/ketqua_B3_tukiemtra.png)

---

## Nhận xét

Accuracy 1.0 ở Bài 2 phản ánh việc bộ Iris nhỏ và các loài tách biệt rõ, không có nghĩa mô hình sẽ đạt kết quả tương tự trên dữ liệu thực tế. Ở Bài 3, score là độ tin cậy mô hình gán cho nhãn chứ không phải xác suất dự đoán đúng; mô hình chỉ dành cho tin nhắn tiếng Anh.
