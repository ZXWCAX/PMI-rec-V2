import numpy as np
from PIL import Image
import onnxruntime as ort
import os
import cv2


def get_all_images_in_folder(root_folder):
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff']
    image_files = []

    for root, dirs, files in os.walk(root_folder):
        for file in files:
            if any(file.lower().endswith(ext) for ext in image_extensions):
                image_files.append(os.path.join(root, file))

    return image_files

class zero_Detect:
    def __init__(self,onnx_model_path,providers=None):
        if providers is None:
            providers = ['CPUExecutionProvider']

        self.session_options = ort.SessionOptions()
        self.session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED

        self.session = ort.InferenceSession(onnx_model_path,
                                            session_options=self.session_options,
                                            providers=providers
                                            )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name


    def preprocess_image(self,image_path, input_size=(224,224)):
        img = Image.open(image_path).convert('RGB')
        img = img.resize(input_size)

        img_array = np.array(img).astype(np.float32) / 255.0

        # HWC -> CHW
        img_array = np.transpose(img_array, (2, 0, 1))
        return np.expand_dims(img_array, axis=0)

    def predict(self,img_file,input_size=(224,224)):
        input_data = self.preprocess_image(img_file,input_size)
        outputs = self.session.run([self.output_name], {self.input_name: input_data})
        probabilities = np.squeeze(outputs[0])
        predicted_class = np.argmax(probabilities)
        return predicted_class, probabilities

    def rotate_image_ccw(self,image_path, degrees):
        """Rotate the image counter-clockwise."""
        img = Image.open(image_path)
        return img.rotate(-degrees, expand=True)  # PIL rotates counter-clockwise by default
