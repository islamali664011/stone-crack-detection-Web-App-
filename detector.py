import cv2
import numpy as np

class StoneCrackDetector:

    def __init__(self):
        self.kernel_3x3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self.kernel_5x5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        self.kernel_7x7 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    def preprocess_image(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        clahe = cv2.createCLAHE(2.0, (8,8))
        return clahe.apply(blurred)

    def detect_edges_canny(self, image):
        return cv2.Canny(image, 50, 150)

    def detect_morphological_cracks(self, image):
        black_hat = cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, self.kernel_7x7)

        if black_hat.max() > 0:
            black_hat = 255 * (black_hat - black_hat.min()) / (black_hat.max() - black_hat.min())

        black_hat = np.uint8(black_hat)
        binary = np.where(black_hat > 10, 255, 0).astype(np.uint8)
        return cv2.morphologyEx(binary, cv2.MORPH_OPEN, self.kernel_3x3)

    def detect_gradient_based_cracks(self, image):
        gx = cv2.Sobel(image, cv2.CV_64F, 1, 0)
        gy = cv2.Sobel(image, cv2.CV_64F, 0, 1)

        grad = np.sqrt(gx**2 + gy**2)
        grad = np.uint8(grad / grad.max() * 255)

        return np.where(grad > 30, 255, 0).astype(np.uint8)

    def combine_detection_methods(self, canny, morph, grad):
        combined = cv2.bitwise_or(canny, morph)
        combined = cv2.bitwise_or(combined, grad)
        return combined

    def detect_cracks(self, image):
        pre = self.preprocess_image(image)

        c = self.detect_edges_canny(pre)
        m = self.detect_morphological_cracks(pre)
        g = self.detect_gradient_based_cracks(pre)

        cracks = self.combine_detection_methods(c, m, g)
        return cracks, pre

    def calculate_crack_metrics(self, cracks):
        pixels = np.sum(cracks > 0)
        total = cracks.size

        return {
            "crack_density": (pixels / total) * 100,
            "crack_pixels": int(pixels)
        }
