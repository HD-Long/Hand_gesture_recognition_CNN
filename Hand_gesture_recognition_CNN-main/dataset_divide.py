import os
import shutil
from sklearn.model_selection import train_test_split

# Đường dẫn đến thư mục chứa dataset
dataset_path = r'C:\\Windows\\System32\\Hand_gesture_recognition_CNN-main\\data'
train_path = r'C:\\Windows\\System32\\Hand_gesture_recognition_CNN-main\\dataset\\train'
test_path = r'C:\\Windows\\System32\\Hand_gesture_recognition_CNN-main\\dataset\\test'

# Tạo thư mục train và test nếu chưa tồn tại
if not os.path.exists(train_path):
    os.makedirs(train_path)
if not os.path.exists(test_path):
    os.makedirs(test_path)

# Lấy danh sách các lớp (subdirectories trong dataset)
classnames = os.listdir(dataset_path)

# Chia các file ảnh trong mỗi lớp thành 80/20
for class_name in classnames:
    # Đường dẫn đến thư mục lớp
    class_path = os.path.join(dataset_path, class_name)
    
    # Lấy danh sách tất cả các ảnh trong lớp
    image_paths = [os.path.join(class_path, fname) for fname in os.listdir(class_path)]
    
    # Chia thành 80% cho train và 20% cho test
    train_images, test_images = train_test_split(image_paths, test_size=0.2, random_state=42)

    # Tạo thư mục cho lớp trong thư mục train và test nếu chưa có
    train_class_path = os.path.join(train_path, class_name)
    test_class_path = os.path.join(test_path, class_name)

    if not os.path.exists(train_class_path):
        os.makedirs(train_class_path)
    if not os.path.exists(test_class_path):
        os.makedirs(test_class_path)

    # Di chuyển các ảnh vào thư mục tương ứng
    for img in train_images:
        shutil.copy(img, train_class_path)
    for img in test_images:
        shutil.copy(img, test_class_path)

print("[INFO] Đã chia dữ liệu thành công.")