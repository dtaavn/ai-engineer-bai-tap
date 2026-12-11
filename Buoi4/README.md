# Báo cáo Bài thực hành Buổi 4 – Đánh giá độ chính xác và chi phí dự đoán sai

Học viên: Đào Tú Anh · Khóa AI Engineer (AIBK-01) · Môi trường: Google Colab (Python 3, TensorFlow/Keras)

| Bài | Notebook | Chủ đề |
|---|---|---|
| 1 | 01_dropout_fashion_mnist.ipynb | Ảnh hưởng của Dropout trên Fashion-MNIST |
| 2 | 02_chi_phi_canh_bao_sai.ipynb | Chi phí cảnh báo sai theo ngưỡng (mô hình dự báo hủy tour v2) |

## Bài 1 – Ảnh hưởng của Dropout
Hai lượt chỉ khác `dropout`; giữ nguyên learning_rate 0,001, 128 nơ-ron, 15 epoch, batch_size 32, seed cố định.

| dropout | Train accuracy | Val accuracy |
|---|---|---|
| 0 | 0,920 | 0,818 |
| 0,3 | 0,889 | 0,837 |

Dropout cải thiện val accuracy (0,818 lên 0,837) trong khi train accuracy giảm; khoảng cách train–val thu hẹp, tức mô hình bớt học vẹt. Chỉ là một lần chạy, một seed nên chưa đủ để kết luận chắc chắn.

## Bài 2 – Chi phí cảnh báo sai
Cảnh báo khi xác suất ≥ ngưỡng. FP tốn 1 triệu đồng, FN tốn 3 triệu đồng. Bộ kiểm thử 1000 đơn, 116 đơn hủy.

| Ngưỡng | FP | FN | Tổng thiệt hại |
|---|---|---|---|
| 0,20 | 77 | 17 | 128 triệu đồng |
| 0,30 | 46 | 31 | 139 triệu đồng |

**Kết luận:** ngưỡng 0,20 có chi phí thấp hơn (chênh 11 triệu), vì mỗi đơn hủy bị bỏ sót đắt gấp 3 lần một lần báo nhầm. Kết luận phụ thuộc vào tỉ lệ chi phí 1 : 3.
