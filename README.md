# Name That LLM: Kaggle

> Cuộc thi: https://www.kaggle.com/competitions/name-that-llm
> Khẩu hiệu: *"Identify the model behind the text"*

## Mục tiêu project

Xây một bộ phân loại nhận vào **một đoạn văn do AI viết** và đoán **mô hình nào trong 18 LLM** (của 6 tổ chức) đã viết ra nó.
Bộ phân loại phải **tổng quát hoá sang prompt mới**, vì test dùng các prompt không có trong train.

**Mục tiêu đo được:**
1. Có pipeline baseline nộp được (notebook offline, xuất `submission.parquet`) trước **2026-12-20**.
2. Có cross-validation chia theo `prompt_id` (GroupKFold), và điểm CV khớp với Public LB.
3. Vượt ngưỡng balanced accuracy **0.70** trên Public LB (các notebook public tốt nhất hiện ở khoảng 0.69–0.73).
4. Chọn 2 bài nộp cuối (một an toàn, một mạo hiểm) trước **2027-01-14 23:59 UTC**.

## Tài liệu

| File | Nội dung |
|---|---|
| [docs/competition.md](docs/competition.md) | Bài toán, 18 lớp, metric, định dạng nộp bài |
| [docs/data.md](docs/data.md) | Mô tả dữ liệu, cột, kích thước, các lưu ý khi validate |
| [docs/timeline-rules.md](docs/timeline-rules.md) | Mốc thời gian, luật, giới hạn phần cứng |
| [docs/project-structure.md](docs/project-structure.md) | Cấu trúc thư mục đề xuất và quy ước |
| [docs/approach-ideas.md](docs/approach-ideas.md) | Các hướng tiếp cận ứng viên, xếp theo thứ tự thử |
| [docs/data-analysis.md](docs/data-analysis.md) | Kết quả EDA và baseline TF-IDF (CV 0.326) |
| [docs/kaggle-guide.md](docs/kaggle-guide.md) | **Cách chạy pipeline fine-tune trên Kaggle GPU** (notebook train + submit) |
| [docs/experiments.md](docs/experiments.md) | Nhật ký thí nghiệm và điểm CV |

## Nguồn và độ tin cậy

Trang Kaggle hiển thị bằng JavaScript nên không đọc trực tiếp được nội dung. Các thông tin ở đây lấy từ README của các repo lời giải công khai và các notebook public, **không phải văn bản chính thức của Kaggle**. Cần **đối chiếu lại trên tab Overview / Data / Rules** khi đã đăng nhập (đặc biệt là deadline, giới hạn runtime và luật về dữ liệu ngoài).

- https://github.com/raju-sah/kaggle-name-that-llm
- https://github.com/rexziywbang/name-llm-challenge
- https://www.kaggle.com/code/lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote
- https://www.kaggle.com/code/estopadilla/0-689-real-glm-5-3-likelihood-on-2xt4
