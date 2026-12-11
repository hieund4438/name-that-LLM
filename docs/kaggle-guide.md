# Hướng dẫn chạy pipeline fine-tune trên Kaggle GPU

Cloud dev không có GPU, nên **train và nộp bài đều chạy trên Kaggle**. Có 2 notebook trong `notebooks/kaggle/`:

| Notebook | Chạy ở đâu | Internet | Việc làm |
|---|---|---|---|
| `ntl_train.ipynb` | Kaggle, GPU T4 x2 | **On** | Train 5 fold một thí nghiệm, lưu checkpoint + OOF vào output |
| `ntl_submit.ipynb` | Kaggle, GPU T4 x2 | **Off** | Inference test ẩn, blend với TF-IDF, gán Hungarian, ghi `submission.parquet` |

Cả hai đều **tự chứa**: toàn bộ `src/` và `configs/` được nhúng vào ô code đầu tiên. Không cần clone repo hay tạo dataset chứa code.
Sau khi sửa `src/` hoặc `configs/`, chạy lại `python scripts/build_kaggle_notebooks.py` rồi upload lại notebook.

## Bước 0: một lần duy nhất
1. Đăng nhập Kaggle, vào trang cuộc thi và bấm **Join Competition** (đồng ý luật).
2. Xác minh số điện thoại tài khoản (Settings → Phone verification). Không xác minh thì không bật được GPU và Internet.
3. Quota GPU là khoảng 30 giờ/tuần. Xem ở Settings hoặc trên thanh bên phải khi mở notebook.

## Bước 1: chạy notebook TRAIN
1. Kaggle → **Code → New Notebook → File → Import Notebook**, chọn `notebooks/kaggle/ntl_train.ipynb` (tải từ GitHub về máy trước).
2. Panel bên phải:
   - **Accelerator: GPU T4 x2**.
   - **Internet: On**.
   - **Add Input** → tìm *Name That LLM* (Competitions) → Add.
   - (Tuỳ chọn, cho Qwen3) **Add Input → Models** → tìm *Qwen3* → chọn framework *Transformers*, biến thể `4b` (hoặc `8b`). Ghi lại đường dẫn hiện ra, ví dụ `/kaggle/input/qwen-3/transformers/4b/1`.
3. Ở ô **CHỌN THÍ NGHIỆM**, sửa:
   - `CONFIG`: bắt đầu với `configs/exp002_deberta_v3_base.yaml`.
   - `OVERRIDES`: để trống, hoặc ví dụ `["model_name=/kaggle/input/qwen-3/transformers/4b/1"]` nếu dùng model gắn từ Kaggle Models.
4. Chạy thử nhanh (tuỳ chọn): đặt `OVERRIDES = ["epochs=1"]`, `FOLDS = [0]`, bấm Run All để chắc mọi thứ chạy. Rồi trả lại như cũ.
5. Bấm **Save Version → Save & Run All (Commit)**. Bản commit chạy nền, có thể đóng tab. Giới hạn 12 giờ mỗi phiên.
6. Khi xong, mở version đó → tab **Output**: có `models/<exp_id>/` (fold0..4, `oof_probs.npy`, `cv.json`) và `wheels/` (peft). Điểm CV in ở ô cuối và nằm trong `cv.json`.
7. Ghi CV vào `docs/experiments.md`.

Mỗi GPU chạy một tiến trình, fold chia xen kẽ (GPU0: 0,2,4; GPU1: 1,3). Log chi tiết nằm trong `train_<exp_id>_gpu*.log`.

Thời gian **ước tính** trên 2×T4 (chưa đo, sẽ cập nhật sau lần chạy đầu):

| Config | Mô hình | Ước tính cả 5 fold | Ghi chú |
|---|---|---|---|
| `exp002_deberta_v3_base` | DeBERTa-v3-base, full fine-tune | 40–60 phút | Bắt đầu từ đây |
| `exp003_deberta_v3_large` | DeBERTa-v3-large | 2–3 giờ | |
| `exp004_qwen3_4b_lora` | Qwen3-4B + LoRA r=16, base fp16 | 2–3 giờ | |
| `exp005_qwen3_8b_qlora` | Qwen3-8B + QLoRA 4-bit | 4–6 giờ | Cần `bitsandbytes` (notebook tự cài và lưu wheel) |

Nếu một thí nghiệm quá 12 giờ: tách thành 2 lần commit với `FOLDS = [0, 1, 2]` và `FOLDS = [3, 4]` rồi gộp output, hoặc giảm `epochs` / `max_len`.

## Bước 2: chạy notebook SUBMIT
1. **Import Notebook** `notebooks/kaggle/ntl_submit.ipynb`.
2. Panel bên phải:
   - **Accelerator: GPU T4 x2**. **Internet: Off** (bắt buộc).
   - **Add Input** → cuộc thi *Name That LLM*.
   - **Add Input → Your Work → Notebooks** → chọn notebook TRAIN → chọn đúng version. Lặp lại cho mỗi thí nghiệm muốn blend.
   - Với thí nghiệm LoRA: gắn thêm base model (Kaggle Models *Qwen3*, đúng kích cỡ đã train).
3. Ô **CẤU HÌNH**: với LoRA, điền `BASE_MODELS = {"exp004_qwen3_4b_lora": "/kaggle/input/qwen-3/transformers/4b/1"}`. DeBERTa không cần gì vì checkpoint đã chứa đủ trọng số.
4. Bấm **Save Version → Save & Run All**. Khi commit chạy, test chỉ có 3 dòng placeholder nên rất nhanh. Kiểm tra ô cuối in ra `submission.parquet`.
5. Mở version vừa chạy → **Submit to Competition** (hoặc từ trang cuộc thi → Submit Prediction → chọn notebook + version). Kaggle chạy lại notebook trên test ẩn ~4,000 dòng, giới hạn 9 giờ.

Notebook submit làm theo thứ tự:
1. Tìm mọi `models/<exp_id>/config.yaml` trong `/kaggle/input`, kiểm tra `folds.csv` khớp cách chia hiện tại.
2. Inference từng fold (chia 2 GPU), lấy trung bình xác suất 5 fold.
3. Train TF-IDF + đặc trưng phong cách trên CPU (~2 phút), lấy OOF và xác suất test.
4. Học trọng số blend trên OOF (tối thiểu log-loss), so 4 cách hậu xử lý trên OOF: argmax, bias theo lớp, Hungarian, bias + Hungarian. Chọn cách tốt nhất.
5. Gom test thành cụm theo chủ đề (≈ n/18 cụm), gán Hungarian trong từng cụm, ghi `submission.parquet`.

Không có thí nghiệm deep nào thì notebook vẫn nộp được bằng TF-IDF (dùng để thử quy trình nộp trước).

## Chạy local (CPU)
```bash
pip install -r requirements.txt
bash scripts/smoke_test.sh                  # model tí hon, kiểm tra code path train/predict
python -m src.train --config configs/exp002_deberta_v3_base.yaml --folds 0 --set epochs=1   # rất chậm trên CPU
python scripts/build_kaggle_notebooks.py    # sinh lại 2 notebook sau khi sửa src/
```

## Lỗi hay gặp
- **CUDA out of memory**: giảm `batch_size` và tăng `grad_accum` tương ứng, bật `grad_checkpointing=true`, hoặc giảm `max_len` xuống 384 (văn bản dài nhất ~400 token).
- **`No module named peft`** trong notebook submit: chưa gắn output notebook train (chứa `wheels/`). Gắn lại input.
- **`[skip] ... folds.csv differs`**: OOF được train với dữ liệu hoặc seed khác. Train lại thí nghiệm đó.
- **Qwen3 không nhận** (`model_type qwen3` lạ): image Kaggle có transformers cũ. Thêm ô `pip install -U transformers` ở notebook train, và lưu wheel giống peft cho notebook submit.
