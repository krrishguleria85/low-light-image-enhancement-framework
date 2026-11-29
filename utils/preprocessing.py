from PIL import Image
import numpy as np
import cv2


class ImagePreprocessor:
    def __init__(self, target_size=(512, 512)):
        self.target_size = target_size

    def load_image(self, image_path):
        """
        Load image from path and convert to RGB.
        """
        image = Image.open(image_path).convert("RGB")
        return image

    def resize_image(self, image):
        """
        Resize image to target size.
        """
        return image.resize(self.target_size)

    def normalize_image(self, image):
        """
        Convert PIL image to NumPy array and normalize to [0,1].
        """
        image = np.array(image).astype(np.float32) / 255.0
        return image

    def denormalize_image(self, image):
        """
        Convert normalized image back to uint8.
        """
        image = np.clip(image * 255, 0, 255).astype(np.uint8)
        return image

    def numpy_to_pil(self, image):
        """
        Convert NumPy array to PIL Image.
        """
        return Image.fromarray(image)

    def pil_to_numpy(self, image):
        """
        Convert PIL Image to NumPy array.
        """
        return np.array(image)

    def save_image(self, image, output_path):
        """
        Save PIL image.
        """
        image.save(output_path)

    def show_image_info(self, image):
        """
        Print image information.
        """
        print(f"Image Size : {image.size}")
        print(f"Image Mode : {image.mode}")