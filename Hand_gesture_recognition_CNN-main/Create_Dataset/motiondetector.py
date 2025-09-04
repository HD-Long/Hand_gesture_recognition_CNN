import cv2
import imutils

class MotionDetector:
    def __init__(self, accumWeight=0.5):
        self.accumWeight = accumWeight
        self.bg = None

    def update(self, image):
        # Làm mịn ảnh để giảm nhiễu
        image = cv2.GaussianBlur(image, (5, 5), 0)

        if self.bg is None:
            self.bg = image.copy().astype("float")
            return

        # Cập nhật mô hình nền
        cv2.accumulateWeighted(image, self.bg, self.accumWeight)

    def detect(self, image, tVal=25, minArea=500):
        # Tính sự khác biệt tuyệt đối giữa nền và khung hình hiện tại
        delta = cv2.absdiff(self.bg.astype("uint8"), image)

        # Ngưỡng hóa ảnh khác biệt
        thresh = cv2.threshold(delta, tVal, 255, cv2.THRESH_BINARY)[1]

        # Làm mịn và xử lý hình thái để giảm nhiễu
        thresh = cv2.GaussianBlur(thresh, (5, 5), 0)
        thresh = cv2.dilate(thresh, None, iterations=2)
        thresh = cv2.erode(thresh, None, iterations=1)

        # Tìm các contour trong ảnh
        cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = cnts[0] if imutils.is_cv2() else cnts[1]

        # Nếu không tìm thấy contour nào, trả về None
        if len(cnts) == 0:
            return None

        # Lấy contour lớn nhất
        largest_contour = max(cnts, key=cv2.contourArea)

        # Bỏ qua các vùng có diện tích nhỏ hơn ngưỡng
        if cv2.contourArea(largest_contour) < minArea:
            return None

        return (thresh, largest_contour)
