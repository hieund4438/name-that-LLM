# Timeline và luật

## Mốc thời gian (UTC, cần đối chiếu trên Kaggle)
| Ngày | Sự kiện |
|---|---|
| 2026-10-14 | Mở cuộc thi |
| **2027-01-06** | Hạn chót tham gia và ghép đội (Entry / Team Merger). Sau ngày này cũng không publish kernel được nữa |
| **2027-01-14 23:59** | Hạn nộp bài cuối (14/01 23:59 UTC là 15/01 06:59 giờ Việt Nam) |

**Phải bấm "Join Competition" và chấp nhận luật trước 2027-01-06**, nếu không sẽ không được nộp bài.

## Luật chính
- Đội tối đa **5 người**.
- **5 lượt nộp mỗi ngày**. Chọn **2 bài nộp cuối** để chấm private.
- Không gán nhãn thủ công dữ liệu validation hoặc test.
- Không chia sẻ code riêng ra ngoài đội. Code chia sẻ công khai phải dùng license OSI cho phép dùng thương mại.
- Dữ liệu ngoài và mô hình pretrained phải miễn phí và công khai (hoặc đạt Reasonableness Standard). Dữ liệu sinh từ API của các mô hình này hiện **chưa rõ có được phép không**.

## Giới hạn notebook khi chấm
- Thời gian chạy tối đa **540 phút (9 giờ)** trên CPU hoặc GPU.
- **Tắt internet** khi chấm. Mọi trọng số mô hình và package phải được đưa lên trước dưới dạng Kaggle Dataset hoặc Model.
- Phần cứng: CPU 4 nhân + 30 GB RAM, hoặc GPU **1× P100 hoặc 2× T4** + 29 GB RAM.
- Quota GPU miễn phí khoảng 30 giờ mỗi tuần mỗi tài khoản.
- Vì vậy: mô hình cỡ khoảng 8B (4-bit hoặc fp16, chia trên 2×T4) là thực tế. Mô hình từ 27B trở lên cần lượng tử hoá mạnh và kiểm tra thời gian kỹ trên 4,000 đoạn văn.
