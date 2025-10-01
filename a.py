import cv2

for i in range(3):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(f"✅ Camera hoạt động tại index {i}")
        cap.release()
    else:
        print(f"❌ Camera index {i} không mở được")
