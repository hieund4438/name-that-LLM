# Nhật ký thí nghiệm

CV: 5 fold StratifiedGroupKFold theo `prompt_id`, seed 42 (`src/data.py`). "Hungarian (cụm)" = gom cụm theo chủ đề trong từng fold rồi gán, giống cách làm trên test.

| exp_id | Mô tả | CV argmax | CV + Hungarian (cụm) | Public LB | Thời gian inference | Ghi chú |
|---|---|---|---|---|---|---|
| exp001 | Baseline TF-IDF char_wb 1–4 + word 1–2, LogReg C=10 | 0.326 | 0.422 | | | Hungarian theo prompt thật: 0.423 |
| exp001b | exp001 + 85 đặc trưng phong cách (`src/features.py`) | 0.341 | 0.423 | | ~2 phút CPU | Dùng trong notebook submit (`tfidf_style`) |
| blend | exp001 + exp001b, blend hình học trên OOF | 0.370 | 0.479 | | | Trọng số học trên chính OOF, hơi lạc quan |
| exp002 | DeBERTa-v3-base full FT (`configs/exp002_*`), 6 epoch | 0.317 | 0.404 (Hungarian theo prompt thật) | 0.371 (blend exp002 + tfidf_style, 2026-12-09) | ~15–20 phút (ước) | org_acc 0.714. Yếu hơn TF-IDF ở cấp model; LB ≈ mức argmax nên nghi Hungarian không giúp trên test |
| exp003 | DeBERTa-v3-large full FT | | | | | Chưa chạy |
| exp004 | Qwen3-4B + LoRA r=16 | | | | | Chưa chạy |
| exp005 | Qwen3-8B + QLoRA 4-bit | | | | | Chưa chạy |

## Ghi chú
- Gom cụm theo prompt (TF-IDF từ nội dung → SVD 128 → Ward) khôi phục prompt rất tốt trên train: ARI 0.98, purity 0.98 khi gom cả 2,699 dòng; ARI 0.99 khi gom trong từng fold (~540 dòng). Cụm có kích cỡ 4–36 khi gom toàn bộ.
- Gán Hungarian (mỗi mô hình tối đa ceil(n/18) dòng mỗi cụm) tăng **~+0.09 đến +0.11 BA** cho TF-IDF. Điều kiện: test cũng là lưới prompt × 18 mô hình (chưa kiểm chứng được, test ẩn).
- Bias theo lớp (cross-fit) không giúp TF-IDF (0.370 → 0.370).
