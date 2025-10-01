
import os
import cv2
import matplotlib.pyplot as plt
from collections import defaultdict
from ultralytics import YOLOv10

# Load model đã huấn luyện
model = YOLOv10("runs/detect/train5/weights/best.pt")

# Class
class_names = ['fire']

# Thư mục ảnh test và kết quả
image_dir = "data/train/images"  # sửa nếu test/val
output_dir = "runs/test_results"
os.makedirs(output_dir, exist_ok=True)

# Dữ liệu thống kê
detections_per_class = defaultdict(int)
confidence_per_class = defaultdict(list)

# Duyệt ảnh
image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

for filename in image_files:
    image_path = os.path.join(image_dir, filename)
    image = cv2.imread(image_path)

    if image is None:
        print(f"❌ Không đọc được ảnh: {filename}")
        continue

    results = model(image)

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            class_id = int(box.cls)
            confidence = float(box.conf)

            detections_per_class[class_id] += 1
            confidence_per_class[class_id].append(confidence)

            label = f"{class_names[class_id]}: {confidence:.2f}"
            color = (0, 0, 255)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Lưu ảnh
    output_path = os.path.join(output_dir, filename)
    cv2.imwrite(output_path, image)
    print(f"✅ Đã xử lý {filename}")

print("✅ Xử lý xong tất cả ảnh.")

# Vẽ biểu đồ số lượng
plt.figure(figsize=(8, 4))
plt.bar([class_names[c] for c in detections_per_class.keys()],
        [detections_per_class[c] for c in detections_per_class.keys()],
        color='orange')
plt.title("Số lần phát hiện theo class")
plt.xlabel("Class")
plt.ylabel("Số lần phát hiện")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "detections_count.png"))
plt.close()

# Vẽ biểu đồ độ tin cậy trung bình
avg_conf = {
    class_id: sum(confs)/len(confs)
    for class_id, confs in confidence_per_class.items()
}
plt.figure(figsize=(8, 4))
plt.bar([class_names[c] for c in avg_conf.keys()],
        [avg_conf[c] for c in avg_conf.keys()],
        color='green')
plt.title("Độ tin cậy trung bình theo class")
plt.xlabel("Class")
plt.ylabel("Confidence trung bình")
plt.ylim(0, 1)
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "confidence_avg.png"))
plt.close()

print("📊 Đã tạo biểu đồ: detections_count.png & confidence_avg.png trong:", output_dir)
