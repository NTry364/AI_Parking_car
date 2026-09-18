# AI Hỗ Trợ Quản Lý Bãi Đỗ Xe

Dự án này sử dụng mô hình YOLOv8 để phát hiện ô tô và chỗ trống trong ảnh bãi đỗ xe, nhằm hỗ trợ giám sát và quản lý không gian đỗ xe một cách tự động, nhanh chóng và trực quan.

## Mục tiêu dự án

- Phát hiện các xe đang có trong ảnh bãi đỗ xe
- Nhận diện các vị trí chỗ trống còn trống (free slot)
- Hiển thị kết quả trực quan bằng bounding box trên ảnh
- Hỗ trợ triển khai dưới dạng giao diện Streamlit hoặc API backend đơn giản

## Tính năng chính

- Upload ảnh bãi đỗ xe từ máy tính
- Chạy inference bằng mô hình YOLOv8 đã huấn luyện
- Đếm số lượng xe và số chỗ trống
- Hiển thị ảnh gốc và ảnh đã phát hiện kèm box
- Hỗ trợ kiểm thử với ảnh mẫu trong dataset

## Cấu trúc dự án

```text
Model_parking_car/
├── app.py                  # Giao diện Streamlit
├── main.py                 # Script demo chạy inference trên ảnh mẫu
├── server.py               # Backend HTTP đơn giản phục vụ API /predict
├── README.md               # Tài liệu dự án
├── requirements.txt        # (nếu có) danh sách dependency
├── datasets/
│   └── DO-XE-39/
│       ├── train/
│       ├── valid/
│       └── test/
├── content/
│   ├── yolov8n.pt
│   ├── yolov8s.pt
│   └── runs/
│       └── detect/
│           └── train/
│               └── weights/
│                   └── best.pt
└── runs/
    └── detect/
        └── predict*/
```

## Yêu cầu hệ thống

- Python 3.9+
- pip
- Virtual environment (khuyến nghị)
- GPU optional, nhưng CPU vẫn chạy được với tốc độ chậm hơn

## Cài đặt

1. Clone hoặc tải project về máy local.

2. Tạo môi trường ảo:

```bash
python -m venv .venv
```

3. Kích hoạt môi trường ảo:

- Windows:

```bash
.venv\Scripts\activate
```

- Linux/macOS:

```bash
source .venv/bin/activate
```

4. Cài đặt các thư viện cần thiết:

```bash
pip install ultralytics streamlit pillow numpy
```

Nếu cần, có thể thêm các gói hỗ trợ khác như:

```bash
pip install tqdm pandas
```

## Chạy ứng dụng

### 1. Giao diện Streamlit

Dùng để upload ảnh và xem trực tiếp kết quả phát hiện:

```bash
streamlit run app.py
```

Sau đó truy cập địa chỉ hiển thị trong terminal, thường là:

```text
http://localhost:8501
```

### 2. Backend API đơn giản

Dự án có một server xử lý ảnh qua endpoint `/predict`:

```bash
python server.py
```

Sau đó mở:

```text
http://localhost:8000
```

Lưu ý: nên truy cập thông qua server này thay vì mở file HTML trực tiếp, vì API cần nhận ảnh và gọi model để dự đoán.

### 3. Chạy demo với ảnh mẫu

```bash
python main.py
```

File này sẽ chạy inference trên ảnh mẫu có sẵn trong dataset, rồi hiển thị/kết quả lưu ảnh đầu ra.

## Cách sử dụng

1. Mở giao diện Streamlit hoặc server API.
2. Chọn ảnh bãi đỗ xe có định dạng JPG/PNG/JPEG.
3. Hệ thống sẽ chạy mô hình YOLO để phát hiện:
   - ô tô
   - vị trí chỗ trống
4. Xem ảnh gốc và ảnh đã được đánh dấu bounding box.
5. Quan sát các thống kê về số lượng xe và chỗ còn trống.

## Model

Dự án hỗ trợ sử dụng model đã huấn luyện trong thư mục:

```text
content/runs/detect/train/weights/best.pt
```

Nếu model chưa được tạo, có thể dùng model pretrain mặc định:

```text
content/yolov8n.pt
```

## Dataset

Dataset mẫu được lưu tại:

```text
datasets/DO-XE-39/
```

Bao gồm các phần:

- train/
- valid/
- test/

Các ảnh kiểm thử có thể dùng để chạy demo hoặc đánh giá kết quả.

## Lưu ý quan trọng

- Kiểm tra đường dẫn model trước khi chạy để đảm bảo file `best.pt` hoặc `yolov8n.pt` tồn tại.
- Nếu chạy trên Windows, nên dùng môi trường ảo phù hợp để tránh lỗi PATH.
- Kết quả phụ thuộc vào chất lượng ảnh, góc chụp và độ rõ của xe trong bãi đỗ.

## Ghi chú

Dự án hiện đang là phiên bản demo/POC cho bài toán hỗ trợ quản lý bãi đỗ xe bằng trí tuệ nhân tạo. Có thể mở rộng thêm các tính năng như:

- đếm xe realtime từ camera
- theo dõi trạng thái bãi đỗ theo thời gian thực
- lưu dữ liệu ra database
- tích hợp dashboard quản trị

## Một số ảnh mẫu để kiểm thử

Bạn có thể thử với ảnh trong thư mục:

```text
content/datasets/DO-XE-39/test/images/
```

hoặc

```text
datasets/DO-XE-39/test/images/
```

## License

Dự án này đang được phát triển cho mục đích học tập và nghiên cứu trong lĩnh vực Computer Vision và quản lý bãi đỗ xe thông minh.