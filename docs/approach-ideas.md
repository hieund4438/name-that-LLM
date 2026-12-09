# Hướng tiếp cận ứng viên (theo thứ tự thử)

Điểm tham khảo từ các repo và notebook public (Public LB, balanced accuracy):
TF-IDF/style + SVM ≈ 0.38 · LoRA fine-tune + ensemble ≈ 0.66 · GLM-5.3 likelihood ≈ 0.69 · Qwen3 8B/27B + feature + GLM vote ≈ 0.73.

1. **Baseline TF-IDF** (char 1–5 gram + word 1–2 gram) với LogisticRegression hoặc LinearSVC, cộng thêm đặc trưng phong cách (độ dài, markdown, dấu câu, em-dash, emoji). Mục tiêu là có pipeline nộp được và CV khớp LB.
2. **Fine-tune encoder hoặc LLM nhỏ** (DeBERTa-v3, Qwen3 ~8B kèm LoRA) làm classifier 18 lớp, train theo fold.
3. **Đặc trưng likelihood**: dùng các LLM open-weight để tính log-prob hoặc perplexity của đoạn văn. Đặc biệt **GLM-5.3** là lớp có trong đề, nên likelihood của nó là tín hiệu mạnh. Cần kiểm tra trọng số có công khai và vừa phần cứng không.
4. **Tận dụng cấu trúc prompt**: gom cụm test theo prompt, centering biểu diễn trong cụm, rồi gán Hungarian với ràng buộc mỗi mô hình một câu trả lời mỗi prompt.
5. **Ensemble + điều chỉnh bias theo lớp** trên OOF để tối đa balanced accuracy.
6. (Chờ luật làm rõ) Bổ sung dữ liệu ngoài, ví dụ một repo dùng 11,928 đoạn văn ngoài để pretrain trước rồi mới fine-tune trên dữ liệu chính thức.
