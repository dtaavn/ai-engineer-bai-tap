# Module 2 – Buổi 1: Tìm bộ temperature và top-p tốt nhất cho DistilGPT2

**Notebook:** [01_temperature_top_p.ipynb](01_temperature_top_p.ipynb) — chạy đầy đủ trên Google Colab, GPU T4, 0 lỗi.

## Đề bài
Thử thay đổi, tìm một bộ top-p và temperature tốt nhất, đưa ra khoảng 5 câu trả lời của mô hình DistilGPT2.

## Cách làm
- **Phần A–D (theo mẫu):** quét riêng temperature, quét riêng top-p; đo bằng Jaccard, Distinct-2, số token.
- **Phần E:**
  - Quét lưới 6 mức temperature × 4 mức top-p = 24 cấu hình, mỗi cấu hình 8 lượt, dùng cùng 8 seed.
  - Thêm 2 thước đo: **rep-4** (mức lặp vòng) và **perplexity của mô hình giám khảo GPT-2 Medium** (mức rời rạc).
  - Chọn cấu hình theo quy tắc viết trước khi chạy: loại cấu hình lặp vòng hoặc rời rạc, rồi lấy Distinct-2 cao nhất.
  - Kiểm tra chéo trên một prompt khác, rồi sinh 5 câu trả lời bằng seed mới.

## Kết quả chính
| | Kết quả |
|---|---|
| Cấu hình được chọn | **temperature = 0,9; top-p = 1,0**. Lựa chọn gần ngang bằng: 0,9 / 0,95 (mạch lạc hơn ở cả 2 prompt) |
| Đối chiếu slide 34 | Slide gợi ý cho "soạn email": T 0,7–1,0; top-p 0,9–1,0. Kết quả nằm trong khoảng này, nhưng với DistilGPT2 thì nửa dưới của khoảng vẫn lặp vòng |
| Lặp vòng | 15/24 cấu hình (T hoặc p thấp) bị lặp vòng. T = 0,2 cho Distinct-2 chỉ 0,04 |
| 5 câu trả lời | Distinct-2 = 0,788. Câu nào cũng mở đầu đúng ngữ cảnh, nhưng sau 1–2 câu thì lạc đề. 1/5 câu vẫn lặp vòng, 2/5 câu bịa tên người ký hoặc tổ chức |

**Kết luận:** tham số giải mã chỉ thay đổi cách chọn token, không sửa được giới hạn của một mô hình nhỏ chưa qua instruction tuning. Hạn chế và hướng thử tiếp nằm ở cuối notebook.

## Tài liệu tham khảo
- Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020). The curious case of neural text degeneration. *ICLR 2020*. https://arxiv.org/abs/1904.09751
- Li, J., Galley, M., Brockett, C., Gao, J., & Dolan, B. (2016). A diversity-promoting objective function for neural conversation models. *NAACL-HLT 2016*, 110–119. https://doi.org/10.18653/v1/N16-1014
