import cv2
import numpy as np
from sklearn.metrics import pairwise
import imutils

class GestureDetector:
    def __init__(self):
        pass

    def detect(self, thresh, cnt):
        # Tính convex hull và xác định các điểm cực trị
        hull = cv2.convexHull(cnt)
        extLeft = tuple(hull[hull[:, :, 0].argmin()][0])
        extRight = tuple(hull[hull[:, :, 0].argmax()][0])
        extTop = tuple(hull[hull[:, :, 1].argmin()][0])
        extBot = tuple(hull[hull[:, :, 1].argmax()][0])

        # Tính tọa độ trung tâm và bán kính vùng lòng bàn tay
        cX = (extLeft[0] + extRight[0]) // 2
        cY = (extTop[1] + extBot[1]) // 2
        cY = int(cY + (cY * 0.15))

        D = pairwise.euclidean_distances([(cX, cY)], Y=[extLeft, extRight, extTop, extBot])[0]
        maxDist = D[D.argmax()]
        r = int(0.7 * maxDist)  # Bạn có thể thử điều chỉnh tỷ lệ này
        circum = 2 * np.pi * r

        # Vẽ ROI hình tròn quanh lòng bàn tay
        circleROI = np.zeros(thresh.shape[:2], dtype="uint8")
        cv2.circle(circleROI, (cX, cY), r, 255, 1)
        circleROI = cv2.bitwise_and(thresh, thresh, mask=circleROI)

        # Tìm các contour trong ROI
        cnts = cv2.findContours(circleROI.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = cnts[0] if imutils.is_cv2() else cnts[1]
        total = 0

        # Duyệt qua từng contour
        for c in cnts:
            (x, y, w, h) = cv2.boundingRect(c)
            # Cải thiện điều kiện kiểm tra ngón tay
            if cv2.contourArea(c) > 200 and c.shape[0] < circum * 0.25 and (y + h) < cY + (cY * 0.25):
                total += 1

        # Trả về tổng số ngón tay
        return total

    @staticmethod
    def drawText(roi, i, val, color=(0, 255, 0)):
        cv2.putText(roi, str(val), ((i * 50) + 20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)

    @staticmethod
    def drawBox(roi, i, color=(0, 255, 0)):
        cv2.rectangle(roi, ((i * 50) + 10, 10), ((i * 50) + 50, 60), color, 2)
