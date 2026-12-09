# Cấu trúc thư mục đề xuất

```
name-that-llm/
├── README.md               # Mục tiêu, bảng điểm, link docs
├── docs/                   # Tài liệu cuộc thi, nhật ký thí nghiệm
│   └── experiments.md      # Mỗi thí nghiệm một dòng: id, mô tả, CV mean±std, LB
├── data/                   # KHÔNG commit (thêm vào .gitignore)
│   ├── raw/                # train.csv, test.csv, sample_submission.parquet gốc từ Kaggle
│   ├── external/           # Dữ liệu ngoài hợp lệ, ghi rõ nguồn và license
│   └── processed/          # folds.csv, feature cache, embeddings đã tính
├── notebooks/              # Khám phá và notebook nộp bài
│   ├── 01_eda.ipynb
│   ├── 02_baseline_tfidf.ipynb
│   └── kaggle/             # Notebook offline để nộp (inference), giữ tối giản
├── src/                    # Code tái sử dụng, notebook import từ đây
│   ├── config.py           # Đường dẫn, seed, danh sách 18 nhãn
│   ├── data.py             # Đọc dữ liệu, tạo fold theo prompt_id
│   ├── features.py         # Đặc trưng phong cách và TF-IDF
│   ├── models/             # tfidf_linear.py, transformer_lora.py, likelihood.py
│   ├── train.py            # Train theo fold, lưu OOF và trọng số
│   ├── predict.py          # Inference, ghi submission.parquet
│   ├── ensemble.py         # Blend OOF, điều chỉnh bias theo lớp
│   └── metrics.py          # balanced_accuracy, confusion matrix
├── configs/                # YAML cho từng thí nghiệm (mô hình, lr, max_len, ...)
├── models/                 # KHÔNG commit: checkpoint, LoRA adapter, vectorizer
├── oof/                    # Dự đoán out-of-fold (xác suất) cho mỗi thí nghiệm, dùng để ensemble
├── submissions/            # submission_<exp_id>.parquet + ghi chú điểm LB
├── scripts/                # download_data.sh, upload_dataset.sh (kaggle CLI)
├── requirements.txt
└── .gitignore              # data/, models/, *.parquet lớn, .kaggle/
```

## Mục đích từng thư mục
- **data/**: dữ liệu theo vòng đời: gốc (`raw`) → ngoài (`external`) → đã xử lý (`processed`). Không sửa file trong `raw/`.
- **notebooks/**: EDA và thử nhanh. Code dùng lại thì chuyển sang `src/`. `notebooks/kaggle/` chứa đúng notebook sẽ nộp.
- **src/**: code chung, để kết quả tái lập được giữa local và Kaggle.
- **configs/**: mỗi thí nghiệm một file config, đặt tên theo `exp_id` (ví dụ `exp003_deberta_lora.yaml`).
- **models/**: trọng số đã train. Bản dùng để nộp được upload lên **Kaggle Dataset hoặc Model** vì notebook chấm chạy offline.
- **oof/**: xác suất OOF có shape (n_train, 18) và xác suất test cho mỗi thí nghiệm. Đây là đầu vào cho ensemble và cho việc điều chỉnh bias tối ưu balanced accuracy.
- **submissions/**: lưu mọi bài đã nộp kèm điểm LB, để chọn 2 bài cuối.
- **scripts/**: tự động hoá tải dữ liệu bằng `kaggle competitions download -c name-that-llm` và upload dataset.

## Quy ước
- `exp_id` tăng dần (`exp001`, `exp002`, ...), dùng chung cho config, OOF, model và submission.
- Seed cố định = 42. Fold cố định trong `data/processed/folds.csv`.
- Mỗi thí nghiệm ghi một dòng vào `docs/experiments.md`: CV mean ± std, Public LB, thời gian inference.
