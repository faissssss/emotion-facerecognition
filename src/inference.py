import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model
import time

# Initialize MediaPipe Face Detection
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

# Load Model
MODEL_PATH = 'models/emotion_model.h5'
try:
    model = load_model(MODEL_PATH)
    print("Model loaded successfully.")
except:
    print(f"Error: Could not load model from {MODEL_PATH}. Please train the model first.")
    exit()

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

cap = cv2.VideoCapture(0)

with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detection:
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue

        # Flip the image horizontally for a later selfie-view display
        image = cv2.flip(image, 1)
        
        # Convert the BGR image to RGB.
        image.flags.writeable = False
        results = face_detection.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        # Draw the face detection annotations on the image.
        image.flags.writeable = True
        
        if results.detections:
            for detection in results.detections:
                bboxC = detection.location_data.relative_bounding_box
                ih, iw, _ = image.shape
                x, y, w, h = int(bboxC.xmin * iw), int(bboxC.ymin * ih), int(bboxC.width * iw), int(bboxC.height * ih)
                
                # Add some padding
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
                        
                        # Preprocess for model
                        input_data = face_crop_resized / 255.0
                        input_data = input_data.reshape(1, IMG_SIZE, IMG_SIZE, 1)
                        
                        # Predict
                        prediction = model.predict(input_data, verbose=0)
                        emotion_idx = np.argmax(prediction)
                        emotion_label = EMOTIONS[emotion_idx]
                        confidence = np.max(prediction)
                        
                        # Draw bounding box and label
                        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                        cv2.putText(image, f"{emotion_label} ({confidence:.2f})", (x, y - 10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                    except Exception as e:
                        pass # Ignore errors during processing (e.g. empty crop)

        cv2.imshow('Emotion Recognition', image)
        
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
