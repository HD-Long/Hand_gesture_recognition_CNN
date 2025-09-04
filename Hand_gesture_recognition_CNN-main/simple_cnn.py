# Nhập các thư viện cần thiết
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
from keras.callbacks import ModelCheckpoint, EarlyStopping

# In thông báo khi bắt đầu chương trình
print("[started]")

# Định nghĩa tên các lớp (class names)
classnames = [
    'dung', 'video_tiep', 'video_truoc', 'giam_am_luong', 'tang_am_luong'
]

# Khởi tạo mô hình CNN
classifier = Sequential()

# Lớp Convolution và Pooling
classifier.add(Conv2D(32, (5, 5), input_shape=(100, 100, 3), activation='relu'))
classifier.add(MaxPooling2D(pool_size=(2, 2)))

classifier.add(Conv2D(64, (3, 3), activation='relu'))
classifier.add(MaxPooling2D(pool_size=(2, 2)))

# Lớp Flatten và Full connection
classifier.add(Flatten())
classifier.add(Dense(units=128, activation='relu'))
classifier.add(Dropout(0.5))
classifier.add(Dense(units=5, activation='softmax'))

# Biên dịch mô hình
classifier.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Data Augmentation
train_datagen = ImageDataGenerator(rescale=1./255, shear_range=0.2, zoom_range=0.2, horizontal_flip=True)
val_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)  

# Đường dẫn đến dữ liệu
train_data_path = r'C:\\Windows\\System32\\Hand_gesture_recognition_CNN-main\\dataset\\train'
test_data_path = r'C:\\Windows\\System32\\Hand_gesture_recognition_CNN-main\\dataset\\test'  

# Tạo dữ liệu huấn luyện và validation
training_set = train_datagen.flow_from_directory(
    train_data_path, target_size=(100, 100), batch_size=32,
    class_mode='categorical', classes=classnames)

validation_set = val_datagen.flow_from_directory(
    train_data_path, target_size=(100, 100), batch_size=32,
    class_mode='categorical', classes=classnames)

# Tạo dữ liệu test
test_set = test_datagen.flow_from_directory(
    test_data_path, target_size=(100, 100), batch_size=32,
    class_mode='categorical', classes=classnames)

# Callbacks
checkpoint = ModelCheckpoint("best_model.h5", monitor='val_loss', save_best_only=True, mode='min', verbose=1)
early_stop = EarlyStopping(monitor='val_loss', patience=5, verbose=1)

# Huấn luyện mô hình
history = classifier.fit_generator(
    training_set,
    steps_per_epoch=training_set.samples // training_set.batch_size,
    epochs=100,
    validation_data=validation_set,
    validation_steps=validation_set.samples // validation_set.batch_size,
    callbacks=[checkpoint, early_stop]
)

# Đánh giá mô hình trên tập test
test_loss, test_acc = classifier.evaluate_generator(
    test_set,
    steps=test_set.samples // test_set.batch_size
)
print(f"[INFO] Mất mát trên tập test: {test_loss}")
print(f"[INFO] Độ chính xác trên tập test: {test_acc}")

# Lưu mô hình
classifier.save("model.h5")
print("Đã lưu mô hình")

# In các khóa trong history
print("History keys:", history.history.keys())

# Vẽ đồ thị accuracy
plt.plot(history.history.get('accuracy', history.history.get('acc')), label='Training Accuracy')
plt.plot(history.history.get('val_accuracy', history.history.get('val_acc')), label='Validation Accuracy')
plt.title('Độ chính xác của mô hình')
plt.ylabel('Độ chính xác')
plt.xlabel('Epoch')
plt.legend(loc='lower right')
plt.show()

# Vẽ đồ thị loss
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Mất mát của mô hình')
plt.ylabel('Mất mát')
plt.xlabel('Epoch')
plt.legend(loc='upper right')
plt.show()
