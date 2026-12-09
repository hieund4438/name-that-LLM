# Phân tích bộ dữ liệu (EDA)

Dữ liệu đặt tại `data/raw/` (đã git-ignore, không commit). Script tái lập: `notebooks/eda_summary.py`, `notebooks/eda_baseline.py`.

## Tổng quan file
| File | Shape | Cột | Ghi chú |
|---|---|---|---|
| `train.csv` | 2,699 × 4 | `id`, `prompt_id`, `text`, `model` | Không có null, `id` không trùng |
| `test.csv` | **3** × 2 | `id`, `text` | Chỉ là **placeholder**. Test thật (~4,000 dòng) bị ẩn, chỉ xuất hiện khi notebook được chấm |
| `sample_submission.parquet` | 3 × 2 | `id`, `model` | Mọi dòng là `gpt-5.5` |

Hệ quả: không thể xem phân bố test. Notebook nộp bài phải chạy được với bất kỳ số dòng nào, và phải xử lý hết ~4k dòng trong giới hạn 9 giờ.

## Nhãn và cấu trúc prompt
- 18 mô hình, **cân bằng hoàn toàn**: mỗi mô hình 150 dòng (riêng `claude-fable-5` có 149).
- 150 prompt (`p001`…`p150`). 149 prompt có đủ 18 câu trả lời, và mỗi mô hình trả lời mỗi prompt **đúng một lần**. Prompt còn lại có 17 câu (thiếu claude-fable-5).
- Vì vậy train là lưới 150 prompt × 18 mô hình. Nếu test cũng có cấu trúc này (cần kiểm chứng), có thể gom cụm theo prompt rồi gán nhãn bằng Hungarian, mỗi mô hình một câu trả lời trong cụm.

## Đặc điểm văn bản
- Toàn bộ là **một đoạn văn xuôi duy nhất**: không có xuống dòng, không markdown (`#`, `**`, bullet đều 0%).
  → Các dấu hiệu định dạng không dùng được. Phải dựa vào **từ vựng, cú pháp, dấu câu và nhịp văn**.
- Nội dung là văn giàu hình ảnh về chủ đề khoa học hoặc lịch sử (golden ratio, mật mã học, vũ trụ, thần kinh học...). Cả 18 mô hình viết cùng một chủ đề cho mỗi prompt.
- Độ dài: 230–1,900 ký tự, trung vị 670 ký tự (~100 từ). Độ dài **gần như không phân biệt được mô hình** (R² theo mô hình chỉ 0.011, theo prompt 0.062).
- Ký tự non-ASCII nổi bật: em-dash `—` (1,835 lần), nháy cong `’ “ ”`.

| Mô hình | Trung vị ký tự | Em-dash /1k ký tự | % dòng có ký tự non-ASCII |
|---|---|---|---|
| gemini-3.1-pro-preview | 714 | 0.0 | 7% |
| gemini-3.6/3.7/3.8-flash | 583–718 | 0.0 | 21–33% |
| gpt-5.5 / 5.6-* / 6-astra | 644–748 | 0.2–0.6 | 51–69% |
| claude-* (5 mô hình) | 646–732 | 1.2–2.0 | 65–83% |
| glm-5.3 / glm-5.3-flash | 617 / 744 | 2.3 / 2.1 | 85% / 81% |
| kimi-k3 | 595 | 1.2 | 72% |
| qwen3.8-max | 625 | 0.1 | 32% |

→ **Em-dash và nháy cong** tách khá rõ theo hãng: Gemini không dùng em-dash, còn Claude, GLM và Kimi dùng nhiều. Đây là tín hiệu tốt ở cấp tổ chức, nhưng gần như không giúp phân biệt các mô hình trong cùng một họ.

## Baseline nhanh (CV 5 fold, StratifiedGroupKFold theo `prompt_id`)
TF-IDF char_wb 1–4 + word 1–2, LogisticRegression (C=10):
- **Balanced accuracy CV = 0.326** (các fold từ 0.311 đến 0.357). Tham khảo: baseline TF-IDF public đạt khoảng 0.38 trên LB.
- **Đoán đúng tổ chức: 67.7%**. Vậy phần lớn lỗi nằm ở việc nhầm giữa các mô hình cùng họ.
- Recall cao nhất: gemini-3.1-pro-preview (0.67), claude-opus-5 (0.63). Thấp nhất: claude-fable-5 (0.13), glm-5.3-flash (0.15), gpt-5.6-sol (0.17).
- Các cặp hay nhầm nhất: gemini-3.8 ↔ 3.7 ↔ 3.6-flash, gpt-5.6-sol/terra ↔ luna, và **gpt-5.5 ↔ kimi-k3** (cặp khác hãng duy nhất trong top).

## Kết luận và bước tiếp theo
1. Bài toán chính là **phân biệt trong cùng họ** (Gemini flash, GPT-5.6, Claude Opus). Từ vựng bề mặt là chưa đủ, cần biểu diễn sâu hơn (fine-tune LLM, đặc trưng likelihood).
2. Dùng **ràng buộc theo prompt**: so sánh các câu trả lời cùng prompt (centering), rồi gán Hungarian. Cần thử trên CV.
3. Có thể xây **classifier phân cấp**: đoán tổ chức trước (dễ, ~68% ngay với TF-IDF), sau đó dùng mô hình chuyên biệt cho từng họ.
4. Thêm đặc trưng dấu câu (em-dash, nháy cong, dấu `;` `:`) vào baseline.
