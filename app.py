import streamlit as st  # Thư viện để tạo giao diện web
from ultralytics import YOLO  # Thư viện YOLO cho object detection
from PIL import Image  # Thư viện xử lý ảnh
import numpy as np  # Thư viện xử lý mảng

# Hàm load model với cache để tăng hiệu suất
@st.cache_resource
def load_model():
    # Load model YOLO đã được train (best.pt) hoặc pretrained (yolov8n.pt)
    return YOLO("content\\runs\\detect\\train\\weights\\best.pt")

# Load model
model = load_model()

# Tiêu đề ứng dụng
st.title("AI Phát Hiện Xe Trong Bãi Đỗ")
st.write("Upload một ảnh để phát hiện xe hơi và các đối tượng khác.")

import base64
import io

# Hàm chuyển ảnh sang base64 để hiển thị trong HTML
def pil_to_base64(img: Image.Image) -> str:
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()

# Hàm hiển thị 2 ảnh cạnh nhau với khoảng cách (px)
def display_side_by_side(img1: Image.Image, img2: Image.Image, width: int = 400, gap: int = 30):
    b1 = pil_to_base64(img1)
    b2 = pil_to_base64(img2)
    html = f"""
    <div style='display:flex; gap:{gap}px; align-items:flex-start;'>
        <div style='text-align:center;'>
            <img src='data:image/png;base64,{b1}' width='{width}' />
            <div>Ảnh gốc</div>
        </div>
        <div style='text-align:center;'>
            <img src='data:image/png;base64,{b2}' width='{width}' />
            <div>Kết quả phát hiện</div>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)

# Upload file ảnh
uploaded_file = st.file_uploader("Chọn ảnh...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
# Mở ảnh
    image = Image.open(uploaded_file)
    
    # Chuyển ảnh thành mảng numpy để YOLO xử lý
    img_array = np.array(image)
    
    # Dự đoán với thanh tiến trình
    with st.spinner("Đang phân tích ảnh..."):
        results = model.predict(img_array, conf=0.25)  # Ngưỡng confidence 0.25
    
    # Khởi tạo biến đếm tổng số xe và freeslot
    total_cars = 0
    total_freeslot = 0
    
    # Hiển thị kết quả cho từng ảnh (thường chỉ có 1)
    for result in results:
        # Vẽ bounding boxes lên ảnh
        plotted_img = result.plot()
        # Chuyển numpy array thành PIL Image
        plotted_pil = Image.fromarray(plotted_img)
        
        # Hiển thị 2 ảnh cạnh nhau với khoảng cách 30px
        display_side_by_side(image, plotted_pil, width=400, gap=30)

        # Tính tổng số xe và freeslot
        total_cars = 0
        total_freeslot = 0
        if result.boxes:
            for box in result.boxes:
                cls = int(box.cls[0])
                class_name = model.names[cls]
                if class_name.lower() == "car":
                    total_cars += 1
                elif class_name.lower() == "freeslot":
                    total_freeslot += 1

        # Hiển thị chi tiết detections (đơn giản hóa)
        if result.boxes:
            total_objects = len(result.boxes)
            st.write(f"Tổng số đối tượng phát hiện: {total_objects}")
            st.write(f"Tổng số xe phát hiện: {total_cars}")
            st.write(f"Tổng số freeslot: {total_freeslot}")
        else:
            st.write("Không phát hiện đối tượng nào.")
            st.write(f"Tổng số xe phát hiện: 0")
            st.write(f"Tổng số freeslot: 0")