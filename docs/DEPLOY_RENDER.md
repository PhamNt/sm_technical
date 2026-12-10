# Deploy SmartLogistics NYC lên Render Free

Frontend và FastAPI chạy chung một Web Service, dùng chung domain HTTPS.
Máy cá nhân có thể tắt sau khi deploy thành công.

## 1. Đưa cấu hình lên GitHub

Các file cần có trên nhánh `main`: `Dockerfile`, `.dockerignore`,
`requirements-deploy.txt`, `render.yaml`, `backend/app/deploy.py`.
Không upload `frontend/dist`, `.venv` hoặc `node_modules`: Docker tự build/cài đặt.

## 2. Tạo dịch vụ

1. Mở https://dashboard.render.com và đăng nhập bằng GitHub.
2. Chọn **New → Web Service**, kết nối repository `PhamNt/sm_technical`.
3. Nếu chưa thấy repo, cấp quyền cho Render truy cập repository đó trong GitHub.
4. Điền cấu hình:

| Trường | Giá trị |
| --- | --- |
| Name | `smartlogistics-nyc` hoặc tên khác còn trống |
| Branch | `main` |
| Region | Singapore nếu có trong lựa chọn |
| Root Directory | Để trống |
| Language / Runtime | Docker |
| Dockerfile Path | `./Dockerfile` |
| Docker Build Context Directory | `.` nếu có trường này |
| Instance Type | **Free** |
| Health Check Path, trong Advanced | `/health` |
| Docker Command | Để trống, dùng CMD của Dockerfile |

5. Không cần database, secret hoặc biến URL API. Render cấp biến `PORT`.
6. Chọn **Deploy Web Service** và xem build/deploy logs.

Ngoài cách nhập tay, có thể chọn **New → Blueprint**, kết nối repository,
và dùng `render.yaml` đã đặt `plan: free`. Chỉ cần chọn một trong hai cách.

## 3. Kiểm tra sau deploy

Khi Render báo **Live**, mở URL `https://<ten-dich-vu>.onrender.com`:

- `/health`: trả JSON có `status: "ok"`.
- `/`: mở giao diện và hiển thị bản đồ.
- Chọn scenario, Prepare replay, Play.
- Mở Live Sandbox, tạo phiên `load_30`, thử advance và xem risk.
- Mở link bằng điện thoại với mạng di động để kiểm tra truy cập bên ngoài.

Sau các bước này, có thể tắt máy cá nhân. Không cần chạy Uvicorn/Vite tại máy.

## Giới hạn của bản miễn phí

- Free có 512 MB RAM và 0.1 CPU. Replay và ALNS có thể chậm; cần theo dõi RAM
  và logs khi thử kịch bản lớn. Nếu bị Out of Memory, bản đầy đủ cần giảm mức
  sử dụng bộ nhớ hoặc chuyển sang môi trường có nhiều RAM hơn.
- Sau 15 phút không có truy cập, Render cho dịch vụ ngủ; lần mở tiếp theo có
  thể mất khoảng một phút để thức dậy.
- Session live và replay cache nằm trong RAM, mất khi dịch vụ restart/deploy/ngủ.
  Tạo lại session nếu gặp `session_not_found` sau khi quay lại.
- Tối đa hai phiên Live Sandbox đồng thời cho toàn dịch vụ theo giới hạn hiện tại.
- Dữ liệu/model đã đóng trong Docker image được giữ qua restart. File mới ghi
  trong lúc chạy không phải lưu trữ lâu dài.
- Có quota giờ chạy, bandwidth và build. Xem Billing/Usage; không tự nâng sang
  gói trả phí nếu muốn giữ chi phí bằng 0. Khi thêm phương thức thanh toán, cần
  kiểm tra chính sách phí vượt quota và spend limit của tài khoản.
- Bản đồ nền cần kết nối Internet từ trình duyệt người dùng.

## Chẩn đoán nhanh

- **Build failed khi pip/npm cài thư viện:** xem lỗi đầu tiên trong build log,
  kiểm tra registry có phiên bản đã pin. Không tự thay đổi hàng loạt phiên bản
  vì model và artifact có ràng buộc môi trường/hash.
- **Missing artifact / SHA256 mismatch:** đảm bảo dùng toàn bộ repository,
  Root Directory trống; không train hoặc rebuild graph khi khởi động cloud.
- **Không tìm thấy cổng:** để Docker Command trống; CMD đã dùng `0.0.0.0:$PORT`.
- **404 tại trang chủ:** kiểm tra đang deploy commit có `backend/app/deploy.py`
  và Dockerfile mới, thay vì chạy entrypoint `backend.app.main:app` cũ.
- **Hết phiên live:** đóng phiên còn mở hoặc đợi idle timeout 20 phút.

## Trường giao thông của replay trên Linux

Replay dùng `data/deployment/replay_traffic_v2.json`: các giá trị persistent và
hourly speed knots xuất từ môi trường Windows đã tạo kết quả gốc. Thư viện toán
Windows/Linux có thể lệch vài ulp khi tính log/cos/erf, làm SHA256 realization
khác nhau dù seed và dữ liệu giống nhau. File tham chiếu được pin SHA256 trong
`backend/app/replay_traffic.py`; identity gốc vẫn được tính lại và xác minh.
Live Sandbox tiếp tục dùng bộ tạo V2 bình thường, không đọc file replay này.

Chỉ xuất lại bằng `python -m scripts.export_replay_traffic` trên môi trường tái
lập đúng realization ID của tất cả kết quả gốc, rồi kiểm tra và cập nhật hash
trong module. Không cần xuất lại khi deploy. Không sửa metadata thí nghiệm hoặc
bỏ kiểm tra identity để né lỗi này.

## Kiểm tra tại máy (tùy chọn)

Nếu đã cài Docker:

```powershell
docker build -t smartlogistics-nyc .
docker run --rm -p 10000:10000 -e PORT=10000 smartlogistics-nyc
```

Mở http://localhost:10000. Chỉ chạy một worker vì session được lưu trong process.

Nguồn: https://render.com/docs/docker, https://render.com/docs/free,
https://render.com/docs/compute-plans.
