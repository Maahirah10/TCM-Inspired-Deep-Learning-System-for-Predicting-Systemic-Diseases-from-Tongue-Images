import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
import cv2
import pickle

# Load the deep learning model for tongue color prediction
model = load_model("model.h5")

# Load the disease prediction model (if model.sav is used for disease classification)
with open("model.sav", "rb") as f:
    disease_model = pickle.load(f)

def preprocess_image(image_path):
    """Preprocess the input image to match the model's expected format."""
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224))  # Adjust size based on your model
    img = img / 255.0  # Normalize pixel values
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    return img

def predict_tongue_color(image_path):
    """Predict tongue color from the input image."""
    processed_img = preprocess_image(image_path)
    color_prediction = model.predict(processed_img)
    predicted_class = np.argmax(color_prediction, axis=1)[0]
    return predicted_class  # Return the predicted class index

def predict_disease(features):
    """Predict disease using the machine learning model."""
    disease_prediction = disease_model.predict([features])
    return disease_prediction[0]  # Return predicted disease

