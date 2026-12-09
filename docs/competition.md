# Bài toán và metric

## Bài toán
- Loại: **phân loại đa lớp** trên văn bản (18 lớp), một nhãn cho mỗi đoạn văn.
- Đầu vào: một đoạn `text` mà một LLM viết để trả lời một prompt (test không cho biết prompt).
- Đầu ra: tên mô hình (`model`).
- Hình thức: **Featured Code Competition**, nộp bằng notebook Kaggle chạy offline.
- Giải thưởng: $50,000, chia cho 10 giải.

## 18 lớp (6 tổ chức)

| Tổ chức | Mô hình |
|---|---|
| OpenAI | gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra |
| Google | gemini-3.1-pro-preview, gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash |
| Anthropic | claude-fable-5, claude-opus-4-6, claude-opus-4-8, claude-opus-5, claude-sonnet-5 |
| Qwen (Alibaba) | qwen3.8-max |
| ZAI (Zhipu) | glm-5.3, glm-5.3-flash |
| Moonshot AI | kimi-k3 |

> Phần khó nhất là phân biệt **các mô hình cùng họ** (ví dụ các bản gpt-5.6-*, gemini-3.x-flash, claude-opus-*). Phân biệt giữa các tổ chức dễ hơn nhiều.

## Metric: Balanced accuracy
- Bằng trung bình recall của 18 lớp: `BA = (1/18) * Σ_c TP_c / (TP_c + FN_c)`.
- Lớp nào cũng có trọng số như nhau, nên lớp hiếm vẫn quan trọng ngang lớp phổ biến.
- Trong sklearn: `sklearn.metrics.balanced_accuracy_score(y_true, y_pred)`.
- Hệ quả thực tế:
  - Có thể tối ưu thêm bằng cách **điều chỉnh prior / bias theo lớp** trên xác suất dự đoán, để recall giữa các lớp cân bằng hơn.
  - Cân nhắc dùng class weight hoặc sampling cân bằng khi train.
- Leaderboard: **Public = 40%** test, **Private (xếp hạng cuối) = 60%** test.

## Định dạng nộp bài
- Notebook đọc `/kaggle/input/competitions/name-that-llm/test.csv`.
- Ghi file **`submission.parquet`** (parquet, không phải CSV) vào thư mục làm việc, với 2 cột:

| id | model |
|---|---|
| abc123 | claude-opus-5 |

- Bài nộp bị từ chối nếu: thiếu cột, có giá trị null, trùng `id`, hoặc có nhãn ngoài 18 lớp.
- Mẫu: `sample_submission.parquet`.

```python
sub = pd.DataFrame({"id": test["id"], "model": preds})
assert sub["model"].isin(LABELS).all() and sub["id"].is_unique and sub.notna().all().all()
sub.to_parquet("submission.parquet", index=False)
```
