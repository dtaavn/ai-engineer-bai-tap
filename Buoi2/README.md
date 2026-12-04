# Báo cáo Bài thực hành Buổi 2 – Dữ liệu cho AI

Học viên: Đào Tú Anh · Khóa AI Engineer (AIBK-01) · Môi trường: Google Colab (Python 3, CPU)

| Bài | Notebook | Chủ đề |
|---|---|---|
| 1 | BTTH1_B2_M1.ipynb | Chất lượng dữ liệu Titanic: thiếu, trùng, lệch nhãn, rò rỉ, ngoại lệ |
| 2 | BTTH2_B2_M1.ipynb | Chia Train/Test theo thời gian (Bike Sharing) |

## Bài 1 – Chất lượng dữ liệu (Titanic, 891 dòng × 15 cột)

| Vấn đề | Kết quả | Cách xử lý |
|---|---|---|
| Thiếu | deck 688 (≈77%), age 177, embarked 2, embark_town 2 | Bỏ deck; điền age bằng median (28,0); điền embarked bằng mode (S) |
| Trùng | 107 dòng trùng hoàn toàn | Không xóa (chưa chắc là cùng một người) |
| Lệch nhãn | 549 không sống sót / 342 sống sót (≈62% / 38%) | Lệch nhẹ; dùng stratified khi chia để giữ tỷ lệ |
| Rò rỉ | `alive` mã hóa lại `survived`; `class` trùng `pclass` | Loại `alive` và `class` khỏi đặc trưng |
| Ngoại lệ | fare tối đa 512,33 (median 14,45); 116 dòng vượt ngưỡng IQR, 104 dòng ở hạng 1 | Giữ nguyên (giá vé hạng 1 là thật) |

**Tác động của việc điền median:** std của tuổi giảm từ 14,53 xuống 13,02 và tạo đỉnh giả ở tuổi 28. Nhóm thiếu tuổi (177 người) không phải mẫu ngẫu nhiên: 76,8% là hạng 3, tỷ lệ sống sót 0,294 so với 0,406 ở nhóm có tuổi. Nên điền chung một số có thể tạo tín hiệu giả cho mô hình.

**Bài tự luyện:**
- Điền mean: giữ mean gốc (29,70) nhưng kéo median lên 29,7; điền median giữ median gốc nhưng mean hạ còn 29,36.
- Điền median theo hạng vé giữ được chênh lệch giữa các hạng (37 / 29 / 24), điền chung làm các hạng gần nhau hơn (35 / 28 / 28).
- Median tính trên Train = 28,5, trên toàn bộ = 28,0. Khác ít, nhưng nguyên tắc là chỉ tính từ Train rồi áp cho Test để tránh rò rỉ từ tiền xử lý.

**Cách giảm rủi ro (câu hỏi trợ giảng 1):** điền theo hạng vé và thêm cột `age_missing` để mô hình biết giá trị đã được điền.

## Bài 2 – Train/Test theo thời gian (17.379 dòng, 01/2011 – 12/2012)

Cùng một mô hình RandomForest, chỉ đổi cách chia:

| Cách chia | MAE | RMSE | R² |
|---|---|---|---|
| random | 25,22 | 42,20 | 0,944 |
| stratified | 25,50 | 42,56 | 0,946 |
| group theo ngày | 26,52 | 44,48 | 0,937 |
| stratified + group theo ngày | 28,82 | 50,41 | 0,921 |
| time (Test = 07/08–31/12/2012) | 44,83 | 69,77 | 0,900 |
| walk-forward (TB 4 lần) | 58,28 (std 13,79) | 86,81 (std 16,41) | 0,746 |

**Kết luận (câu hỏi trợ giảng 2):** điểm đẹp nhất của random/stratified phản ánh đánh giá dễ dãi, vì giờ kề nhau nằm ở cả Train lẫn Test. Với bài toán dự báo, nên dùng `time` và `walk_forward` (Train luôn trước Test). Walk-forward còn cho thấy chất lượng không ổn định theo thời gian (R² từ 0,40 ở lần 1 lên 0,92 ở lần 4), vì lần 1 chỉ có dữ liệu 2011 để học. Nhu cầu 2012 cao hơn 2011 (mean 174,6 ở Train so với 248,6 ở Test của `time`).

## Bài học
1. Ba loại rò rỉ đã gặp: rò nhãn (`alive`), rò từ tiền xử lý (median tính trên toàn bộ), rò theo thời gian (chia ngẫu nhiên).
2. Điểm cao chưa chắc đáng tin: phải xem cách chia dữ liệu có mô phỏng đúng tình huống triển khai hay không.
