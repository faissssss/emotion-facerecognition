import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model
import time

# Page config
st.set_page_config(page_title="Emotion Recognition Demo", page_icon="😊")

st.title("Face Emotion Recognition Demo")
st.write("This app detects faces and recognizes emotions in real-time.")

# Initialize MediaPipe
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

# Load Model
@st.cache_resource
def load_emotion_model():
    model_path = 'models/emotion_model.h5'
    try:
        model = load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_emotion_model()

EMOTIONS = {
    0: 'Happy',
    1: 'Sad',
    2: 'Neutral',
    3: 'Angry',
    4: 'Surprise',
    5: 'Disgust',
    6: 'Fear'
}

IMG_SIZE = 48

# Run button
run = st.checkbox('Start Webcam')
FRAME_WINDOW = st.image([])

cap = cv2.VideoCapture(0)

if run:
    with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detection:
        frame_count = 0
        current_faces = []
        
        while run:
            success, image = cap.read()
            if not success:
                st.warning("Could not read from webcam.")
                break

            # Flip the image horizontally
            image = cv2.flip(image, 1)
            
            # Convert the BGR image to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            frame_count += 1
            
            # Process every 5th frame to improve performance
            if frame_count % 5 == 0:
                current_faces = [] # Reset for new detection
                image.flags.writeable = False
                results = face_detection.process(image_rgb)
                image.flags.writeable = True
                
                if results.detections:
                    for detection in results.detections:
                        bboxC = detection.location_data.relative_bounding_box
                        ih, iw, _ = image.shape
                        x, y, w, h = int(bboxC.xmin * iw), int(bboxC.ymin * ih), int(bboxC.width * iw), int(bboxC.height * ih)
                        
                        # Padding
                        padding = 20
                        x = max(0, x - padding)
                        y = max(0, y - padding)
                        w = min(iw - x, w + 2 * padding)
                        h = min(ih - y, h + 2 * padding)
                        
                        if w > 0 and h > 0:
                            face_crop = image[y:y+h, x:x+w]
                            try:
                                face_crop_gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                                face_crop_resized = cv2.resize(face_crop_gray, (IMG_SIZE, IMG_SIZE))
                                
                                # Preprocess
                                input_data = face_crop_resized / 255.0
                                input_data = input_data.reshape(1, IMG_SIZE, IMG_SIZE, 1)
                                
                                # Predict
                                if model:
                                    prediction = model.predict(input_data, verbose=0)
                                    emotion_idx = np.argmax(prediction)
                                    emotion_label = EMOTIONS[emotion_idx]
                                    confidence = np.max(prediction)
                                    
                                    # Store in list
                                    current_faces.append((x, y, w, h, emotion_label, confidence))
                            except Exception as e:
                                pass

            # Draw annotations from the persistent list
            for (x, y, w, h, label, conf) in current_faces:
                cv2.rectangle(image_rgb, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(image_rgb, f"{label} ({conf:.2f})", (x, y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            # Display in Streamlit
            FRAME_WINDOW.image(image_rgb)
            
            # Stop if checkbox unchecked (handled by while loop condition, but good to check)
            # Streamlit reruns the script on interaction, so 'run' variable updates.
            # However, inside a while loop, we need to manually break if we want to be responsive to other UI elements?
            # Actually, Streamlit's model is to rerun the whole script. A while loop blocks that.
            # But for a simple webcam loop, this is the standard pattern.
            
else:
    cap.release()
    st.write("Check 'Start Webcam' to begin.")
