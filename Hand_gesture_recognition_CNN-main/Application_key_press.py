
from Create_Dataset.motiondetector import MotionDetector
import numpy as np
import cv2
from keras.preprocessing import image
import keyboard  
from PIL import Image
import imutils
from keras.models import load_model

classnames = [     
    'dung',                           
    'video_tiep',           
    'video_truoc',          
    'giam_am_luong',  
    'tang_am_luong'   
]

key_press = [     
    'k',                
    ['shift', 'n'],       
    ['shift', 'p'],        
    'volume down',        
    'volume up'             
]

# Load model
loaded_model = load_model("best_model.h5")
print("Đã tải model")

camera = cv2.VideoCapture(0)
ROI = "10,350,225,590"

(top, right, bot, left) = np.int32(ROI.split(","))
md = MotionDetector()
numFrames = 0
consec = 0
previous = "none"
pred = "nil"

while True:
    grabbed, frame = camera.read()
    frame = cv2.flip(frame, 1)
    frame = imutils.resize(frame, width=600)
    clone = frame.copy()

    roi = frame[top:bot, right:left]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)

    if numFrames < 32:
        md.update(gray)
    else:
        skin = md.detect(gray)
        
        if skin is not None:
            (thresh, c) = skin
            (_, cnts, _) = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if len(cnts) > 0:
                c = max(cnts, key=cv2.contourArea)
                (x, y, w, h) = cv2.boundingRect(c)
                logo = thresh[y:y + h, x:x + w]
                logo = cv2.resize(logo, (100, 100))
                logo = cv2.cvtColor(logo, cv2.COLOR_GRAY2RGB)
                im_pil = Image.fromarray(logo)
                img_pred = image.img_to_array(im_pil)
                img_pred = np.expand_dims(img_pred, axis=0)
                rslt = loaded_model.predict(img_pred)
                A = np.array(rslt[0])
                maximum_indices = np.where(A == max(rslt[0]))
                pred = str(classnames[int(maximum_indices[0][0])])

                # Display prediction
                cv2.putText(clone, pred, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                cv2.drawContours(clone, [c + (right, top)], -1, (0, 255, 0), 2)

            if previous == pred:
                consec += 1

            previous = pred

            if consec > 50:
                print(f"Thực hiện hành động: {pred}")
                action = key_press[int(maximum_indices[0][0])]

                if isinstance(action, list):  
                
                    keyboard.send('+'.join(action))  
                else: 
                    keyboard.press_and_release(action)  

                consec = 0

    # Vẽ vùng ROI
    cv2.rectangle(clone, (left, top), (right, bot), (0, 0, 255), 2)
    cv2.imshow("Frame", clone)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    numFrames += 1

camera.release()
cv2.destroyAllWindows()
