# Buổi 6: Từ văn bản đến mô hình ngôn ngữ

**Mới bắt đầu?** Đọc [GIAI_THICH_CHO_NGUOI_MOI.md](GIAI_THICH_CHO_NGUOI_MOI.md): giải thích từng phần cho người mới, kèm bảng đối chiếu slide Buổi 6 ↔ ô code trong notebook.

**Notebook:** [01_tu_van_ban_den_mo_hinh_ngon_ngu.ipynb](01_tu_van_ban_den_mo_hinh_ngon_ngu.ipynb) — chạy đầy đủ trên Google Colab, GPU T4, 0 lỗi.

## Nội dung

- **Phần A–E (theo đề):** văn bản → token → token ID → embedding → mô hình Gated Recurrent Unit (GRU) dự đoán token kế tiếp → sinh chuỗi bằng greedy và sampling → GRU trên bộ tin Reuters → so sánh với DistilGPT2 (mô hình Transformer huấn luyện sẵn) → semantic search (tìm kiếm theo nghĩa) bằng Sentence Transformer.
- **Phần F (phân tích mở rộng):**
  - F1: trả lời các ô 🤔 / ✏️ về tokenizer và embedding.
  - F2: chẩn đoán GRU nhỏ, đặt cạnh các baseline (mốc so sánh đơn giản).
  - F3: sửa cách dừng sớm của GRU Reuters.
  - F4: sửa lỗi trong phép so sánh với DistilGPT2.
  - F5: thí nghiệm temperature.
  - F6: semantic search với 4 loại truy vấn khó.
  - Cuối notebook: kết luận, hạn chế và hướng nghiên cứu tiếp.

## Kết quả chính

| Thí nghiệm | Kết quả |
|---|---|
| Tokenizer | `mô hình hóa`: tokenizer theo từ biến `hóa` thành `<unk>` (token không biết). Byte-Pair Encoding (BPE) của GPT-2 cắt cụm từ này thành 10 token, trong khi `model` chỉ là 1 token |
| GRU 30 câu | Train 97% / test 13,2%, perplexity test khoảng 15.570. Thua baseline bigram (15,1%). 38% nhãn test chưa từng xuất hiện trong train |
| GRU Reuters | Dừng sớm theo validation loss thay vì train loss: perplexity 598 → **132**, top-1 21,7% → 23,4%, top-5 38,1% → 42,2%. Tính riêng các nhãn là từ thật thì hai bản gần như ngang nhau (21,7% so với 21,2%) |
| DistilGPT2 | Con số 1,3% ở ô gốc là do lỗi `position_ids` khi đệm trái. Sau khi sửa: **17,1%** top-1, khớp với khi chạy từng prompt riêng. Vẫn thấp hơn GRU (22,8%) vì dữ liệu Reuters đã được xử lý lại, khác văn bản tự nhiên |
| Temperature | T = 0,2 → 2,0: số chuỗi khác nhau tăng 1 → 20, tỷ lệ cặp từ có trong kho giảm còn 38–54% |
| Semantic search | Tìm được câu đúng ngay cả khi hỏi bằng tiếng Anh (cosine 0,81). Nhưng với truy vấn ngoài chủ đề, hệ thống vẫn trả về kết quả (0,22), nên cần đặt ngưỡng |

## Hạn chế chính

- Dữ liệu nhỏ, chỉ chạy với 1 seed.
- Dữ liệu Reuters đã được xử lý sẵn: chữ thường, không có dấu câu.
- GRU và GPT-2 dùng đơn vị token khác nhau.
- Chưa huấn luyện Transformer trên cùng dữ liệu.

Chi tiết ở cuối notebook.

Nguồn lý thuyết: slide Buổi 6 "Từ văn bản đến LLM" (Rikkei AIBK-01).
