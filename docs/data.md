# Dữ liệu

License: **CC BY-SA 4.0**. Đường dẫn trên Kaggle: `/kaggle/input/competitions/name-that-llm/`.

| File | Số dòng (xấp xỉ) | Cột | Ghi chú |
|---|---|---|---|
| `train.csv` | ~2,699 đoạn văn trên 150 prompt | `id`, `prompt_id`, `text`, `model` | `model` là nhãn |
| `test.csv` | 3 dòng placeholder, test thật ~4,000 dòng bị ẩn | `id`, `text` | Prompt **không trùng** với train |
| `sample_submission.parquet` | | `id`, `model` | Mẫu định dạng nộp |

Mỗi prompt có khoảng 18 câu trả lời (2,699 / 150 ≈ 18), tức gần như **mỗi mô hình trả lời mỗi prompt một lần**. Cấu trúc này giúp ích theo hai cách:
- Có thể so sánh các câu trả lời **cho cùng một prompt** với nhau (một repo báo cáo tăng 9 điểm khi "centering" biểu diễn ẩn theo các câu trả lời cùng prompt).
- Test không cho `prompt_id`, nhưng có thể **gom cụm các đoạn test theo prompt** (bằng embedding hoặc TF-IDF), rồi dùng ràng buộc "mỗi mô hình xuất hiện khoảng một lần mỗi cụm" (gán bằng Hungarian assignment). Cần kiểm tra giả thuyết này trên train trước.

## Validation
- **Bắt buộc dùng GroupKFold theo `prompt_id`**, vì test là prompt mới. Chia ngẫu nhiên theo dòng sẽ làm lộ chủ đề và cho điểm CV ảo cao.
- Khuyến nghị: 5 fold, `StratifiedGroupKFold` (nhóm theo `prompt_id`, stratify theo `model`), cố định seed và lưu file chia fold vào `data/processed/folds.csv`.
- Train nhỏ (~2.7k), nên phương sai giữa các fold lớn. Báo cáo cả mean và std, và chỉ coi một cải tiến là thật khi nó vượt khoảng 1 điểm.

## Việc cần làm trong EDA (`notebooks/01_eda.ipynb`)
- Phân bố nhãn, số câu trả lời mỗi prompt, độ dài văn bản theo mô hình.
- Các dấu hiệu phong cách: markdown (`#`, `**`, bullet), em-dash, emoji, tiêu đề, cụm mở đầu và kết thúc.
- Ma trận nhầm lẫn của baseline, để xem các cặp mô hình khó phân biệt.
- So sánh phân bố độ dài và chủ đề giữa train và test.

## Dữ liệu ngoài
- Phải miễn phí và công khai cho mọi người (hoặc đạt "Reasonableness Standard").
- Luật về **dữ liệu sinh từ API** chưa rõ (host chưa trả lời tính đến 2026-10-17). Cần xem Discussion trước khi dùng.
