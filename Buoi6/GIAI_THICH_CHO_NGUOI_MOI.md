# Buổi 6 — Giải thích cho người mới: slide ↔ bài tập

Tài liệu này giải thích notebook [01_tu_van_ban_den_mo_hinh_ngon_ngu.ipynb](01_tu_van_ban_den_mo_hinh_ngon_ngu.ipynb) cho người mới bắt đầu. Mỗi phần trả lời 4 câu: **slide nói gì → ô code làm gì → kết quả ra sao → kết quả có ý nghĩa gì**. Thuật ngữ được viết đầy đủ trước, sau đó mới viết tắt.

Slide dùng ở đây là "Bài 6 – Từ văn bản đến LLM: Nền tảng của AI tạo sinh" (Rikkei AIBK-01). Số trang trong ngoặc là số trang slide.

---

## 0. Bức tranh tổng thể (slide 4)

Slide 4 vẽ một dây chuyền 5 bước. Mọi LLM (Large Language Model — mô hình ngôn ngữ lớn) như ChatGPT hay Claude đều chạy theo dây chuyền này:

```
Văn bản → Tokenization → Embedding → Transformer → Prediction & Generation
(câu chữ)  (cắt thành token)  (đổi thành vector)  (kết hợp ngữ cảnh)  (đoán từng token, ghép thành câu)
```

Notebook dựng lại một **phiên bản tí hon** của dây chuyền này. Điểm khác duy nhất: ở bước 3, bài dùng **GRU (Gated Recurrent Unit)** thay cho Transformer, vì GRU nhỏ và dễ huấn luyện hơn. Transformer thật chỉ xuất hiện ở phần DistilGPT2.

### Bảng đối chiếu nhanh

| Slide | Khái niệm | Nằm ở đâu trong notebook |
|---|---|---|
| 5 | Token, word, character | Phần A1, F1 |
| 6 | Tokenizer, vocabulary, token ID | Phần A2, F1 |
| 7 | Subword, BPE, context window | F1 (GPT-2 BPE), Phần B (độ dài ngữ cảnh = 4 và 8) |
| 9 | Token ID → embedding vector | Phần A3, F1 |
| 10 | Embedding space, cosine similarity | Phần tìm kiếm câu tương tự, F6 |
| 11 | Semantic search | Phần tìm kiếm câu tương tự, F6 |
| 13–16 | Attention, causal masking | Phần B (chỉ nhìn token phía trước), DistilGPT2 |
| 18–21 | Transformer | DistilGPT2, F4 |
| 23 | Language model và LLM | GRU (mô hình ngôn ngữ tí hon) và DistilGPT2 |
| 24 | Next-token prediction | Phần C, C1, hàm sinh câu |
| 25 | Pretraining, fine-tuning, inference | GRU (tự huấn luyện) và DistilGPT2 (pretrained, chỉ dùng để suy luận) |
| 26 | Sampling, temperature, top-p | Phần D, F5 |
| 28–29 | Foundation model, mô hình mở | DistilGPT2 tải từ Hugging Face |
| 31 | Giới hạn của LLM | F2, F4, F6, phần kết luận |

---

## 1. Token là gì? (slide 5, 6, 7) → Phần A1, A2, F1

**Slide nói:**
- **Token** là đơn vị mà tokenizer (bộ tách token) tạo ra để mô hình xử lý. Một token có thể là cả từ, một mảnh của từ, dấu câu, hoặc một chuỗi byte (slide 5).
- Có 3 cách cắt (slide 5):
  - theo từ (word-level): "unbelievable" là 1 token;
  - theo ký tự (character-level): 13 token;
  - theo mảnh từ (subword-level, ví dụ BPE của GPT-2): 3 token "un | believ | able".
- **Lưu ý tiếng Việt** (slide 5): dấu cách không luôn trùng với ranh giới từ. Ví dụ "mô hình" là 1 từ nhưng có 2 âm tiết cách nhau.
- **Vocabulary** (bộ từ vựng) là tập token mà tokenizer biết. Mỗi token có một **token ID**. Token ID chỉ là mã định danh, không mang ý nghĩa (slide 6).
- **BPE (Byte-Pair Encoding)** xây bộ từ vựng bằng cách gộp dần các cặp ký tự hay đứng cạnh nhau. Subword giúp xử lý từ hiếm tốt hơn. Số token ảnh hưởng tới giới hạn sử dụng, độ trễ và chi phí (slide 7).

**Notebook làm:**
- **A1:** tokenizer của bài tách theo khoảng trắng, tức là word-level. Câu "LLM dự đoán token tiếp theo!" thành 7 token.
- **A2:** gán ID. "mô" → 69, "hình" → 47. Token không có trong bộ từ vựng thành `<unk>` (unknown, không biết), ID = 1.
- **F1:** so sánh tokenizer của bài với BPE của GPT-2.

**Kết quả:**

| Cụm từ | Tokenizer của bài (word-level) | BPE của GPT-2 (subword) |
|---|---|---|
| "mô hình" | 2 token | 7 token |
| "mô hình hóa" | 3 token, nhưng "hóa" thành `<unk>` | 10 token |
| "model" | – | 1 token |
| "modeling" | – | 2 token (mod + eling) |

**Ý nghĩa:**
- Tokenizer theo từ gặp **từ lạ** thì đành bỏ qua. Lỗi này gọi là OOV (out-of-vocabulary, ngoài bộ từ vựng). Đây chính là lý do slide 7 nói subword xử lý từ hiếm tốt hơn.
- BPE của GPT-2 không bao giờ bỏ qua từ nào, nhưng cắt tiếng Việt rất vụn, vì nó học chủ yếu từ văn bản tiếng Anh. Kết hợp với slide 7: tiếng Việt tốn nhiều token hơn, nên đắt hơn và chậm hơn khi gọi API.
- Ví dụ "mod + eling" giống ví dụ "un + believ + able" trên slide 5: mảnh subword **không nhất thiết** trùng với gốc từ trong ngữ pháp.

---

## 2. Token ID → Embedding (slide 9, 10) → Phần A3, F1

**Slide nói:**
- Token ID đi qua **Embedding Layer** (lớp nhúng) để thành một **dense vector** (vector dày đặc), tức là một dãy số (slide 9).
- Lớp này thực chất là một bảng tra cứu có kích thước |V| × d: |V| là số token trong bộ từ vựng, d là số chiều của vector.
- Mã 105 không "cao hơn" mã 104 (slide 9).
- Slide 10 so sánh **one-hot vector** (chỉ có một số 1, còn lại toàn số 0, không thể hiện được từ nào giống từ nào) với **dense vector** (học được quan hệ ngữ nghĩa, các từ gần nghĩa nằm gần nhau).

**Notebook làm:**
- **A3:** tạo lớp Embedding với 147 token × 8 chiều. Vector của "mô" trước khi huấn luyện là [-0.014, -0.037, ...].
- **Ô ✏️ của đề:** đổi số chiều từ 8 lên 16.

**Kết quả:** đầu ra đổi từ (1, 2, 8) thành (1, 2, 16). Số tham số tăng từ 147 × 8 = 1.176 lên 147 × 16 = 2.352. Phép tính này chính là bảng |V| × d trên slide 9.

**Ý nghĩa:**
- Các con số trước khi huấn luyện là **ngẫu nhiên**. Embedding chỉ mang nghĩa sau khi mô hình học từ dữ liệu.
- Hình minh họa "chó, mèo nằm gần nhau" trên slide 10 là kết quả **sau** khi học, không phải trước.

---

## 3. Tạo bài tập "ngữ cảnh → token kế tiếp" (slide 7, 16, 24) → Phần B

**Slide nói:**
- **Context window** (cửa sổ ngữ cảnh) là giới hạn số token mô hình xử lý được trong một lần (slide 7).
- **Causal masking** (che token tương lai): mỗi vị trí chỉ được nhìn các token hiện tại và **trước nó**, không được nhìn token phía sau (slide 16).

**Notebook làm:**
- Từ mỗi câu, lấy 4 token liên tiếp làm câu hỏi và token ngay sau làm đáp án. Ví dụ: ngữ cảnh ["embedding", "vector", "biểu", "diễn"] → đáp án "token".
- Chia 30 câu thành 24 câu train (để học) và 6 câu test (để kiểm tra). Kết quả là 201 câu hỏi để học và 53 câu để kiểm tra.

**Ý nghĩa:**
- Con số 4 là một **context window tí hon**. LLM thật có context window hàng chục đến hàng trăm nghìn token.
- Mô hình chỉ thấy các token **phía trước** đáp án. Đây là cùng ý tưởng với causal masking trên slide 16, dù GRU đạt được điều đó theo cách khác Transformer: GRU đọc tuần tự từ trái sang phải.
- Chia train/test **theo câu** để câu kiểm tra không lọt vào bài học. Nếu lọt vào, điểm kiểm tra sẽ cao giả.

---

## 4. Huấn luyện mô hình đoán token kế tiếp (slide 23, 24, 25) → Phần C, C1, F2

**Slide nói:**
- **Language model** (mô hình ngôn ngữ) ước lượng xác suất của chuỗi văn bản. "Lớn" (Large) nghĩa là mô hình to và dữ liệu nhiều (slide 23).
- Slide 23 nhấn mạnh: khả năng sinh văn bản **không đồng nghĩa** với việc mô hình kiểm chứng được sự thật.
- Slide 24 mô tả vòng lặp: từ chuỗi hiện có → tính **phân phối xác suất** cho token tiếp theo → chọn một token → nối vào chuỗi → lặp lại.
- **Training** (huấn luyện) thay đổi trọng số của mô hình. **Inference** (suy luận) dùng trọng số đã học để ra kết quả (slide 25).

**Notebook làm:** đây là bước **training** trên slide 25. Mô hình có 3 lớp:
1. Embedding — đổi ID thành vector (slide 9).
2. GRU — đọc 4 token theo thứ tự và giữ lại "ý chính", giống người đọc câu từ trái sang phải.
3. Dense + softmax — chấm điểm cho cả 147 token, rồi softmax đổi điểm thành xác suất cộng lại bằng 100%. Đây là "phân phối xác suất" trên slide 24.

**Kết quả** (F2):

| | Train | Test | Đoán bừa đều nhau |
|---|---|---|---|
| Độ chính xác (accuracy) | 97,0% | 13,2% | 0,7% |
| Perplexity (độ bối rối) | 1,1 | khoảng 15.570 | 147 |

- **Perplexity** = e^loss. Hiểu đơn giản: mô hình đang phân vân giữa khoảng bao nhiêu lựa chọn. Đoán bừa đều nhau giữa 147 token thì perplexity = 147.
- **Baseline bigram** (chỉ nhìn 1 token ngay trước) đúng 15,1%, **cao hơn** GRU nhìn 4 token.
- 38% đáp án trong tập test chưa từng xuất hiện trong bài học, nên không mô hình nào đoán đúng được.

**Ý nghĩa:**
- Train 97% nhưng test 13% là **overfitting** (học thuộc lòng), giống học sinh thuộc đáp án đề cũ.
- Ô 💬 C1: với "mô hình ngôn ngữ dự đoán", mô hình đoán "token" với xác suất 99,8%. Đáp án này đúng vì câu đó có trong bài học. Nhưng 99,8% là **mức tự tin**, không phải xác suất đúng. Đây chính là ý của slide 23: sinh văn bản trôi chảy không có nghĩa là kiểm chứng được sự thật.

---

## 5. Sinh câu: greedy, sampling, temperature (slide 24, 26) → Phần D, F5

**Slide nói:**
- Mô hình **không nhất thiết** luôn chọn token có xác suất cao nhất. Cách chọn tùy theo chiến lược giải mã: greedy, sampling, top-k, top-p (slide 24).
- **Temperature** (nhiệt độ) thay đổi độ phân tán của xác suất (slide 26):
  - T = 0,5: xác suất dồn vào token "học" (khoảng 0,8);
  - T = 1,5: các token gần ngang nhau.
- **Top-p** giữ lại tập token nhỏ nhất có tổng xác suất đạt ngưỡng p. Ví dụ với p = 0,80: 0,50 + 0,25 + 0,15 = 0,90 ≥ 0,80, nên giữ 3 token.
- Slide 26 nhấn mạnh: temperature **không bảo đảm** câu đúng hơn hay sáng tạo hơn.

**Notebook làm:** hàm sinh câu lặp lại vòng của slide 24 (đoán → chọn → nối → đoán tiếp). F5 chạy mỗi mức temperature 20 lần và đo 2 thứ: có bao nhiêu câu khác nhau, và bao nhiêu % cặp từ trong câu sinh ra có thật trong dữ liệu.

**Kết quả** (prompt "mô hình nhận prompt"):

| Cách chọn | Số câu khác nhau / 20 | % cặp từ có thật trong dữ liệu |
|---|---|---|
| Greedy | 1 | 83% |
| T = 0,5 | 3 | 83% |
| T = 1,0 | 8 | 85% |
| T = 2,0 | 20 | 38% |

**Ý nghĩa:** kết quả khớp đúng với slide 26.
- T thấp gần như giống greedy.
- T cao làm câu đa dạng hơn nhưng lộn xộn hơn. Ở T = 2,0, chỉ còn 38% cặp từ có thật trong dữ liệu.
- Đa dạng không có nghĩa là hay hơn.

---

## 6. Dữ liệu thật: Reuters (slide 23, 25) → Phần E, F3

**Notebook làm:** lặp lại đúng bài toán đoán token kế tiếp trên **Reuters**, bộ tin tài chính tiếng Anh có sẵn trong thư viện Keras. Dùng 1.500 bản tin để học, 400 bản tin để kiểm tra, bộ từ vựng 5.000 từ, context window 8 token. Đây là bộ dữ liệu do đề bài chọn. Mục đích là xem cơ chế học khi có nhiều dữ liệu hơn 30 câu.

**F3 tìm ra một vấn đề:**
- Notebook gốc cài "dừng học khi điểm **trên dữ liệu train** hết tiến bộ". Điểm train thì gần như luôn tiến bộ, nên mô hình học đủ 50 vòng (epoch) và ngày càng học thuộc lòng.
- Cách sửa: tách 15% dữ liệu train làm **validation set** (bài kiểm tra phụ), rồi dừng khi điểm trên bài này hết tiến bộ. Tập test chỉ dùng một lần ở cuối để báo cáo.

| | Perplexity | Đúng hạng 1 (top-1) | Đáp án nằm trong 5 lựa chọn đầu (top-5) |
|---|---|---|---|
| Notebook gốc (50 epoch) | 598 | 21,7% | 38,1% |
| Đã sửa (dừng ở epoch 7) | **132** | 23,4% | 42,2% |

**Ý nghĩa:**
- Kết quả tốt hơn rõ rệt, và chỉ cần 10 vòng thay vì 50.
- Nhưng cũng cần nói thẳng: nếu bỏ các đáp án `<unk>` thì độ chính xác gần như không đổi (21,7% so với 21,2%). Mô hình chỉ tốt hơn cách đoán đơn giản "nhìn 1 từ trước" khoảng 3 điểm %.

---

## 7. Mô hình pretrained: DistilGPT2 (slide 18–21, 25, 28, 29) → F4

**Slide nói:**
- **Transformer** là kiến trúc nền tảng của LLM (slide 18–21).
- **Pretraining** (tiền huấn luyện): mô hình học từ dữ liệu rất lớn. **Fine-tuning** (tinh chỉnh): điều chỉnh tiếp cho một mục đích cụ thể (slide 25).
- Có mô hình **mở** (tải về dùng được) và mô hình **đóng** (chỉ dùng qua API) (slide 29).

**Notebook làm:** tải DistilGPT2 về và dùng nó để **suy luận** (inference). DistilGPT2 là một Transformer kiểu decoder-only (slide 20) đã được tiền huấn luyện trên văn bản tiếng Anh, và là mô hình mở. Notebook **không** huấn luyện thêm mô hình này.

**F4 tìm ra một lỗi:** notebook gốc cho DistilGPT2 chỉ đúng 1,3%.
- Nguyên nhân: các câu ngắn được đệm ô trống ở **bên trái** cho bằng độ dài, nhưng code không báo cho mô hình **vị trí thật** của từng token. Transformer ghi nhớ thứ tự bằng vị trí, nên mô hình đọc sai thứ tự.
- Sửa xong, kết quả lên **17,1%**. Kiểm tra chéo bằng cách chạy từng câu riêng (không cần đệm) cũng ra đúng 17,1%.

**Vì sao GPT-2 vẫn thua GRU (22,8%)?** Dữ liệu Reuters trong Keras đã bị viết thường, bỏ dấu câu và bỏ từ hiếm, nên khác văn bản tự nhiên mà GPT-2 từng học. Với câu tiếng Anh bình thường như "The company said its net profit rose to", GPT-2 đoán "$" với xác suất 80%, rất đúng văn phong tin tài chính.

**Ý nghĩa:** muốn so sánh công bằng thì phải **fine-tuning** GPT-2 trên chính dữ liệu Reuters (slide 25). Còn bài học chung: con số nào trông vô lý thì phải kiểm tra lại trước khi kết luận.

---

## 8. Tìm câu tương tự bằng cosine similarity (slide 10, 11) → F6

**Slide nói:**
- **Semantic search** (tìm kiếm theo nghĩa) gồm 4 bước: câu truy vấn → embedding → so sánh vector → xếp hạng tài liệu (slide 11).
- Mức giống nhau giữa hai vector đo bằng **cosine similarity** (độ tương đồng cosine) (slide 10).
- Slide 11 có lưu ý: embedding dùng bên trong LLM và embedding dùng cho tìm kiếm **không nhất thiết** là một.

**Notebook làm:** dùng một mô hình riêng chuyên đổi **cả câu** thành vector (Sentence Transformer đa ngôn ngữ). Đúng như lưu ý của slide 11, đây không phải embedding của GRU. F6 thử thêm 4 kiểu câu hỏi khó.

**Kết quả:**

| Câu hỏi | Câu tìm được | Cosine |
|---|---|---|
| "Vì sao chatbot đôi khi bịa ra thông tin?" | "llm có thể tạo thông tin sai hoặc thiếu căn cứ" | 0,49 |
| "How does temperature affect sampling?" (tiếng Anh) | "temperature thay đổi độ phân tán của xác suất" | 0,81 |
| "Hôm nay Hà Nội có mưa không?" (lạc đề) | "temperature thay đổi độ phân tán..." | 0,22 |

**Ý nghĩa:**
- Mô hình tìm theo **nghĩa**: "bịa" khớp với "thông tin sai" dù không trùng chữ, và câu hỏi tiếng Anh vẫn tìm được câu tiếng Việt.
- Nhưng với câu hỏi lạc đề, hệ thống **vẫn trả về một câu**. Nếu đưa câu đó cho chatbot làm tài liệu, chatbot dễ trả lời sai mà vẫn rất tự tin. Đây là lỗi **hallucination** (bịa thông tin) trên slide 31. Cách khắc phục là đặt ngưỡng điểm: dưới ngưỡng thì trả lời "không tìm thấy".
- Cosine 0,81 **không** có nghĩa là "đúng 81%". Đây là độ giống nhau, không phải xác suất.

---

## 9. Nối bài tập với giới hạn của LLM (slide 31)

| Giới hạn trên slide 31 | Thấy ở đâu trong bài |
|---|---|
| Hallucination (bịa thông tin) | F2: mô hình tự tin 99,8% nhưng thua cách đoán đơn giản. F6: vẫn trả kết quả cho câu hỏi lạc đề |
| Context limitation (giới hạn ngữ cảnh) | Phần B: mô hình chỉ nhìn được 4 hoặc 8 token trước |
| Bias (thiên lệch) | F4: GPT-2 học tiếng Anh tự nhiên nên kém trên dữ liệu đã xử lý và kém với tiếng Việt |
| Cost & latency (chi phí và độ trễ) | F1: tiếng Việt tốn số token gấp nhiều lần tiếng Anh |

Câu chốt của slide 31 cũng là câu chốt của bài: **câu trả lời tự nhiên, mạch lạc không đồng nghĩa với độ chính xác có thể kiểm chứng.**

---

## 10. Nên đọc notebook theo thứ tự nào?

1. Đọc mục 0 ở trên để nắm dây chuyền 5 bước.
2. Mở notebook, đọc phần A → B → C → D (dữ liệu tiếng Việt nhỏ). Đến mỗi phần thì đối chiếu với mục 1–5 của tài liệu này.
3. Đọc phần E (Reuters), DistilGPT2 và tìm kiếm câu tương tự.
4. Đọc phần F (F1–F6): phân tích và kiểm tra lại các con số.
5. Đọc phần kết luận ở cuối notebook: tóm tắt, hạn chế, hướng nghiên cứu tiếp.
