import cv2
import numpy as np
from PIL import Image
import os

# Tạo thư mục output nếu chưa có
os.makedirs("outputs", exist_ok=True)

# 1. Đọc ảnh
img = cv2.imread("images/input.jpg")

if img is None:
    print("Không đọc được ảnh. Hãy kiểm tra đường dẫn images/input.jpg")
    exit()

# 2. Chuyển BGR sang RGB và Gray
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

cv2.imwrite("outputs/gray.jpg", gray)
cv2.imwrite("outputs/hsv.jpg", hsv)

# 3. Tăng độ sáng
bright = cv2.convertScaleAbs(img, alpha=1, beta=50)
cv2.imwrite("outputs/brightness.jpg", bright)

# 4. Tăng tương phản
contrast = cv2.convertScaleAbs(img, alpha=1.5, beta=0)
cv2.imwrite("outputs/contrast.jpg", contrast)

# 5. Làm mượt / giảm nhiễu
blur = cv2.GaussianBlur(img, (5, 5), 0)
cv2.imwrite("outputs/blur.jpg", blur)

# 6. Histogram Equalization cho ảnh xám
equalized = cv2.equalizeHist(gray)
cv2.imwrite("outputs/histogram_equalization.jpg", equalized)

# 7. Segmentation bằng threshold
_, threshold = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
cv2.imwrite("outputs/threshold.jpg", threshold)

# 8. Edge Detection bằng Canny
edges = cv2.Canny(gray, 100, 200)
cv2.imwrite("outputs/edges.jpg", edges)

# 9. Nén ảnh bằng Pillow
pil_img = Image.open("images/input.jpg")
pil_img.save("outputs/compressed.jpg", quality=40)

print("Đã xử lý xong. Kiểm tra thư mục outputs/")