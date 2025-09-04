import cv2
from imutils import paths

# Đường dẫn thư mục chứa tập dữ liệu
image_folder = r"C:\\Windows\\System32\\Hand_gesture_recognition_CNN-main\\data\\video_truoc"

# Load ảnh, chuyển đổi sang grayscale, và làm mờ nhẹ
for imagePath in paths.list_images(image_folder):
    try:
        # Đọc ảnh
        image = cv2.imread(imagePath)
        if image is None:
            print(f"[WARNING] Không thể đọc ảnh: {imagePath}")
            continue

        # Chuyển sang ảnh grayscale và làm mờ
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)

        # Áp dụng threshold cơ bản
        (T, threshInv) = cv2.threshold(blurred, 15, 255, cv2.THRESH_BINARY)

        # Kiểm tra nếu ảnh có đủ vùng sáng (threshInv không trống)
        if cv2.countNonZero(threshInv) == 0:
            print(f"[WARNING] Ảnh không có nội dung để xử lý: {imagePath}")
            continue

        # Tìm contour trong ảnh threshold (OpenCV 3.x)
        image, cnts, hierarchy = cv2.findContours(threshInv.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Nếu không tìm thấy contour nào, bỏ qua ảnh này
        if len(cnts) == 0:
            print(f"[WARNING] Không tìm thấy contour trong ảnh: {imagePath}")
            continue

        # Lấy contour lớn nhất và kiểm tra xem nó có hợp lệ không
        c = max(cnts, key=cv2.contourArea)

        # Kiểm tra xem contour có đủ điểm không (phải có ít nhất 3 điểm để tính diện tích)
        if len(c) < 3:
            print(f"[WARNING] Contour không hợp lệ trong ảnh: {imagePath}")
            continue

        # Tính toán bounding box của contour
        (x, y, w, h) = cv2.boundingRect(c)

        # Kiểm tra kích thước bounding box để tránh những ảnh quá nhỏ hoặc quá lớn
        if w < 10 or h < 10:
            print(f"[WARNING] Kích thước bounding box quá nhỏ trong ảnh: {imagePath}")
            continue

        # Cắt và resize ảnh
        crop = threshInv[y:y+h, x:x+w]
        crop_resized = cv2.resize(crop, (100, 100))

        # Ghi đè ảnh đã xử lý
        cv2.imwrite(imagePath, crop_resized)
        print(f"[INFO] Đã xử lý và lưu: {imagePath}")

    except Exception as e:
        print(f"[ERROR] Lỗi khi xử lý ảnh {imagePath}: {e}")

print("[INFO] Tất cả ảnh đã được xử lý.")
