import cv2
import numpy as np
import imutils
import os
from motiondetector import MotionDetector

# Tạo thư mục lưu ảnh nếu chưa tồn tại
folder = 'data/dung'
if not os.path.exists(folder):
    os.mkdir(folder)

camera = cv2.VideoCapture(0)
ROI = "10,350,225,590"  # Tọa độ ROI
(top, right, bot, left) = np.int32(ROI.split(","))
md = MotionDetector()
numFrames = 0
savedFrames = 0

print("[INFO] Press 'q' to quit the application.")

# Vòng lặp xử lý khung hình
while True:
    # Lấy khung hình từ camera
    grabbed, frame = camera.read()
    if not grabbed:
        print("[INFO] Camera not detected.")
        break

    # Resize và lật khung hình
    frame = imutils.resize(frame, width=600)
    frame = cv2.flip(frame, 1)
    clone = frame.copy()

    # Cắt và xử lý ROI
    roi = frame[top:bot, right:left]
    hand = roi.copy()
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # Hiệu chỉnh mô hình nếu số khung hình nhỏ hơn 32
    if numFrames < 32:
        md.update(gray)
        if numFrames == 31:
            print("[INFO] Calibration completed.")
    else:
        # Phát hiện chuyển động trong ROI
        skin = md.detect(gray)
        if skin is not None:
            (thresh, c) = skin
            masked = cv2.bitwise_and(hand, hand, mask=thresh)

            # Lưu ảnh nếu phát hiện chuyển động
            file_path = os.path.join(folder, f"class{savedFrames:04d}.jpg")
            cv2.imwrite(file_path, masked)
            print(f"[INFO] Saved: {file_path}")
            savedFrames += 1

            # Hiển thị kết quả
            cv2.drawContours(clone, [c + (right, top)], -1, (0, 255, 0), 2)
            cv2.imshow("Mask", masked)
            cv2.imshow("Thresh", thresh)

    # Vẽ khung ROI lên khung hình chính
    cv2.rectangle(clone, (left, top), (right, bot), (0, 0, 255), 2)
    numFrames += 1

    # Hiển thị khung hình chính
    cv2.imshow("Frame", clone)
    key = cv2.waitKey(1) & 0xFF

    # Nhấn 'q' để thoát
    if key == ord("q"):
        break

# Dọn dẹp tài nguyên
camera.release()
cv2.destroyAllWindows()
print("[INFO] Application closed.")
