import cv2
import mediapipe as mp
import os
import time
import pandas as pd
import numpy as np

# Initialize MediaPipe Face Detection
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

# Define emotions mapping (keys to labels)
KEY_TO_EMOTION = {
    'h': 0, # Happy
    's': 1, # Sad
    'n': 2, # Neutral
    'a': 3, # Angry
    'u': 4, # Surprise
    'd': 5, # Disgust
    'f': 6  # Fear
}

EMOTION_NAMES = {
    0: 'Happy',
    1: 'Sad',
    2: 'Neutral',
    3: 'Angry',
    4: 'Surprise',
    5: 'Disgust',
    6: 'Fear'
}

DATA_FILE = 'data/data.csv'

# Ensure data directory exists
os.makedirs('data', exist_ok=True)

# Initialize CSV if it doesn't exist
if not os.path.exists(DATA_FILE):
    df = pd.DataFrame(columns=['emotion', 'pixels'])
    df.to_csv(DATA_FILE, index=False)
    print(f"Created {DATA_FILE}")

cap = cv2.VideoCapture(0)

print("Starting Data Collection...")
print("Press keys to save face: h:Happy, s:Sad, n:Neutral, a:Angry, u:Surprise, d:Disgust, f:Fear")
print("Press 'q' to Quit")

with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detection:
    last_saved_time = 0
    last_saved_emotion = ""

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
        
        face_crop_gray = None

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
                
                cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                
                if w > 0 and h > 0:
                    face_crop = image[y:y+h, x:x+w]
                    try:
                        face_crop = cv2.resize(face_crop, (48, 48))
                        face_crop_gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                    except:
                        pass

        # Display instructions
        cv2.putText(image, "Press: h, s, n, a, u, d, f to Save. q to Quit", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # Display feedback
        if time.time() - last_saved_time < 1.0:
             cv2.putText(image, f"Saved {last_saved_emotion}!", (int(iw/2) - 50, 50), 
                         cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow('Data Collection', image)
        
        key = cv2.waitKey(5) & 0xFF
        if key == ord('q'):
            break
        
        try:
            key_char = chr(key).lower()
        except:
            key_char = None

        if key_char in KEY_TO_EMOTION:
            if face_crop_gray is not None:
                emotion_label = KEY_TO_EMOTION[key_char]
                
                # Flatten pixels to string
                pixels = face_crop_gray.flatten()
                pixels_str = ' '.join(map(str, pixels))
                
                # Append to CSV
                new_data = pd.DataFrame({'emotion': [emotion_label], 'pixels': [pixels_str]})
                new_data.to_csv(DATA_FILE, mode='a', header=False, index=False)
                
                print(f"Saved {EMOTION_NAMES[emotion_label]} face to CSV")
                last_saved_time = time.time()
                last_saved_emotion = EMOTION_NAMES[emotion_label]
            else:
                print("No face detected!")

cap.release()
cv2.destroyAllWindows()
