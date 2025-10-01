# Mô hình Nhận diện Đám cháy sử dụng YOLOv10

Dự án này xây dựng và triển khai một mô hình học sâu có khả năng phát hiện đám cháy trong hình ảnh và video thời gian thực bằng cách sử dụng kiến trúc YOLOv10 tiên tiến.

**Chủ sở hữu dự án:** Nguyễn Phương Nam

---

## Minh họa kết quả

Mô hình có khả năng xác định vị trí của đám cháy và vẽ một hộp giới hạn (bounding box) xung quanh khu vực được phát hiện. Dưới đây là một ví dụ về kết quả phát hiện trên một ảnh trong tập dữ liệu thử nghiệm.

![Ví dụ phát hiện cháy](data/1.png)
![Ví dụ phát hiện cháy](data/2.png)
*Kết quả sẽ được lưu trong thư mục `runs/detect/predict` sau khi chạy.*

---

## Công nghệ sử dụng

## 🚀 Công nghệ sử dụng

Dự án được xây dựng dựa trên các công nghệ và thư viện hiện đại trong lĩnh vực **Thị giác máy tính (Computer Vision)** và **Học sâu (Deep Learning)**:

---

### 🧠 YOLOv10
Kiến trúc phát hiện đối tượng thời gian thực **end-to-end**, mang lại hiệu quả cao về cả **độ chính xác và tốc độ**. Được sử dụng làm nền tảng chính để phát hiện cháy.

![YOLOv10](https://github.com/ultralytics/assets/raw/main/yolov8/banner.png)

---

### 🔥 PyTorch
Framework học sâu mã nguồn mở phổ biến, hỗ trợ tính linh hoạt trong xây dựng và huấn luyện mô hình học sâu.

![PyTorch](https://pytorch.org/assets/images/pytorch-logo.png)

---

### ⚙️ Ultralytics
Thư viện chính thức hỗ trợ các mô hình YOLO (YOLOv5–YOLOv10), cung cấp giao diện dòng lệnh, huấn luyện, inference và export mô hình dễ dàng.

![Ultralytics CLI](https://raw.githubusercontent.com/ultralytics/assets/main/yolov8/yolov8-segment.jpg)

---

### 🖼️ OpenCV
Thư viện xử lý ảnh/video phổ biến nhất hiện nay. Dự án sử dụng OpenCV để **xử lý frame đầu vào** từ video/camera trước khi đưa vào mô hình.

![OpenCV](https://opencv.org/wp-content/uploads/2020/07/cropped-OpenCV_logo_white_600x.png)

---

### 🌐 Gradio
Gradio hỗ trợ tạo giao diện web tương tác nhanh chóng giúp demo mô hình AI trực tiếp trên trình duyệt.

![Gradio](https://raw.githubusercontent.com/gradio-app/gradio/main/.github/header.png)

---

### 📦 Git LFS
**Git Large File Storage** được sử dụng để quản lý các file mô hình `.pt` dung lượng lớn mà Git thông thường không xử lý tốt.

![Git LFS](https://miro.medium.com/v2/resize:fit:1400/1*jNUp7FX2cAh3qlM0c4fFqg.png)


---

## Hướng dẫn Cài đặt

Để thiết lập môi trường và chạy dự án, vui lòng làm theo các bước sau:

**1. Clone Repository**
```bash
git clone <URL_CUA_REPOSITORY>
cd Fire-Detection-model
```

**2. Tạo và kích hoạt môi trường ảo**
Nên sử dụng môi trường ảo để tránh xung đột thư viện.
```bash
python3 -m venv fire-env
source fire-env/bin/activate
```
*(Trên Windows, dùng: `fire-env\Scripts\activate`)*

**3. Cài đặt các thư viện cần thiết**
Cài đặt tất cả các gói phụ thuộc từ tệp `requirements.txt`.
```bash
pip install -r requirements.txt
```

---

## Cách sử dụng

Dự án cung cấp ba cách chính để tương tác với mô hình: huấn luyện, phát hiện qua dòng lệnh và sử dụng giao diện web.

### 1. Huấn luyện (Training)

Để huấn luyện lại mô hình trên bộ dữ liệu của riêng bạn (đã được chuẩn bị theo định dạng YOLO và khai báo trong `data.yaml`), hãy chạy tệp `train.py`.

```bash
python train.py
```
Quá trình huấn luyện sẽ bắt đầu, và các trọng số tốt nhất (`best.pt`) cùng với nhật ký huấn luyện sẽ được lưu trong thư mục `runs/detect/`.

### 2. Phát hiện đối tượng qua Dòng lệnh (Command Line)

Sử dụng tệp `run-fire-derection.py` để phát hiện cháy trên ảnh, video hoặc webcam. Script sẽ yêu cầu bạn chọn chế độ (`image`, `video`, hoặc `cam`).

```bash
python run-fire-derection.py
```

- **Chế độ ảnh:**
  ```
  🔍 Nhập 'image', 'video' hoặc 'cam': image
  📷 Nhập đường dẫn ảnh: data/test/images/your_test_image.jpg
  ```
- **Chế độ video:**
  ```
  🔍 Nhập 'image', 'video' hoặc 'cam': video
  🎞️ Nhập đường dẫn video: path/to/your/video.mp4
  ```
- **Chế độ webcam:**
  ```
  🔍 Nhập 'image', 'video' hoặc 'cam': cam
  🎥 Đang mở camera...
  ```

### 3. Giao diện Web (Gradio App)

Để khởi chạy giao diện web tương tác, hãy chạy tệp `app.py`.

```bash
python app.py
```

Sau đó, truy cập vào địa chỉ URL được cung cấp trong terminal (thường là `http://127.0.0.1:7860`) để mở ứng dụng trên trình duyệt. Tại đây, bạn có thể tải lên hình ảnh/video và tùy chỉnh các tham số để xem kết quả phát hiện.

---