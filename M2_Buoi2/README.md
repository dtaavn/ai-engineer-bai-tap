# Buổi 2 (Module 2): Thiết kế prompt cho 3 bài toán

Notebook: [`01_thiet_ke_prompt.ipynb`](01_thiet_ke_prompt.ipynb), chạy trên Google Colab, GPU T4.

**Đề bài:** tự đề xuất và xây dựng bộ prompt cho 03 bài toán trong phần thực hành, nhận định hiệu quả của prompt, và lưu các thang đo trong notebook.

## Cách làm

- **Mô hình:** Qwen2.5-1.5B-Instruct, giải mã tham lam (`do_sample=False`). Mô hình chỉ chạy suy luận, không fine-tune.
- **3 bài toán:**
  - Trích xuất: SQuAD, chấm bằng Exact Match và token F1.
  - Phân loại cảm xúc: SST-2, chấm bằng Accuracy.
  - Tóm tắt hội thoại: DialogSum, chấm bằng ROUGE-L F1.
- **4 prompt cho mỗi bài toán:**
  - P0: prompt cơ bản của bài mẫu.
  - P1: prompt có cấu trúc của bài mẫu.
  - P2: prompt em đề xuất, zero-shot (không ví dụ), sửa đúng các lỗi đã đọc được.
  - P3: P2 cộng thêm ví dụ mẫu (few-shot).
- **Dữ liệu chấm:**
  - DEV: 20 mẫu của bài mẫu, dùng để đọc lỗi.
  - TEST: 50 mẫu mới, không trùng DEV, dùng để báo cáo kết quả.
  - Chênh lệch giữa các prompt được kiểm tra bằng bootstrap ghép cặp, 5.000 lần lấy mẫu lại.

## Kết quả trên TEST (50 mẫu mỗi bài toán)

| Bài toán | Chỉ số | P0 | P1 | P2 | P3 |
|---|---|---|---|---|---|
| Trích xuất | EM / F1 (%) | 68.0 / 81.8 | **78.0 / 89.3** | 72.0 / 85.9 | **78.0** / 86.9 |
| Phân loại | Accuracy (%) | 94.0 | 88.0 | 94.0 | **96.0** |
| Tóm tắt | ROUGE-L F1 (%) | 14.1 | 18.4 | 23.0 | **24.7** |

## Nhận định

- **Tóm tắt:** P3 tốt hơn P1 khoảng +6.3 điểm ROUGE-L (khoảng tin cậy 95% [2.7; 9.8]).
  - Một phần mức tăng là do viết đúng kiểu của bản tham chiếu (dùng `#Person1#`).
  - Vẫn còn ảo giác (hallucination), nên cần người kiểm tra.
- **Phân loại:**
  - P1 có cấu trúc lại kém P0, trên cả DEV và TEST.
  - P3 thêm quy tắc phân xử và ví dụ khó, nhờ đó sửa được lỗi "chủ đề u buồn nhưng khen phim". P3 hơn P1 khoảng +8 điểm (khoảng tin cậy 95% [2; 16]).
  - P3 chỉ hơn P0 đúng 1 câu.
- **Trích xuất:**
  - Prompt mới không thắng P1: chênh lệch không có ý nghĩa thống kê.
  - P2 có output ngắn hơn khoảng 3 lần và chạy nhanh hơn khoảng 3 lần, vì không phải in khung JSON.
- **Bài học về DEV nhỏ:** trên DEV 20 mẫu, P3 trích xuất trông tệ nhất (EM 60%); trên TEST nó lại ngang P1 (78%). Kết luận chỉ dựa trên 20 mẫu là không đáng tin.

Trong notebook có:

- Giải thích từng phần: 📖 trước ô code, 🔎 sau ô code, có đối chiếu với slide.
- Câu trả lời cho mọi câu hỏi của bài mẫu, nằm ngay dưới mỗi câu hỏi.
- Phần đọc lỗi cụ thể của từng prompt.
- Giới hạn của bài làm và tài liệu tham khảo theo APA 7.
