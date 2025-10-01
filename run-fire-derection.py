import cv2
from ultralytics import YOLOv10
import yaml

# Load YOLOv8/YOLOv10 model đã huấn luyện
model = YOLOv10("runs/detect/train5/weights/best.pt")

# Load class names từ data.yaml
with open("data.yaml", "r") as f:
    data = yaml.safe_load(f)
    classes = data['names']

def draw_bounding_box(img, class_id, confidence, x, y, x_plus_w, y_plus_h):
    if class_id < len(classes):
        label = f"{classes[class_id]}: {confidence:.2f}"
        color = (0, 255, 0)
        cv2.rectangle(img, (x, y), (x_plus_w, y_plus_h), color, 2)
        cv2.putText(img, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

def process_frame(frame):
    results = model(frame)
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            class_id = int(box.cls)
            confidence = float(box.conf)
            draw_bounding_box(frame, class_id, confidence, x1, y1, x2, y2)
    return frame

def process_image(image_path):
    image = cv2.imread(image_path)
    if image is not None:
        processed_image = process_frame(image)
        cv2.imshow("Fire Detection - Image", processed_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("❌ Error: Could not read the image.")

def process_video(video_source):
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print("❌ Error: Cannot open video/camera.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = process_frame(frame)
        cv2.imshow("Fire Detection - Video", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC để thoát
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    mode = input("🔍 Nhập 'image', 'video' hoặc 'cam': ").strip().lower()
    if mode == "image":
        path = input("📷 Nhập đường dẫn ảnh: ").strip()
        process_image(path)
    elif mode == "video":
        path = input("🎞️ Nhập đường dẫn video: ").strip()
        process_video(path)
    elif mode == "cam":
        print("🎥 Đang mở camera...")
        process_video(1)  # webcam mặc định (ID 0)
    else:
        print("⚠️ Lựa chọn không hợp lệ.")
