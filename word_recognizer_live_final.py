import cv2
import mediapipe as mp
import numpy as np
import pickle

print("--- REAL-TIME WORD TRANSLATOR STARTING (INSTANT GUESS MODE) ---")

# --- Load Trained Model ---
try:
    # Use the new model filename
    with open('sign_words_model_final.pkl', 'rb') as f:
        model = pickle.load(f)
    print("Word Model loaded successfully. Opening webcam...")
except FileNotFoundError:
    print("ERROR: sign_words_model_final.pkl not found. Run the training script (word_model_trainer_final.py) first!")
    exit()

# --- MediaPipe Setup ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# --- Real-Time Recognition Loop ---
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: continue

    frame = cv2.flip(frame, 1)
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    image.flags.writeable = False
    results = hands.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    final_display_text = "No Hand Detected"

    # 1. Extract, Normalize, and Predict
    try:
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                keypoints_raw = np.array([[res.x, res.y, res.z] for res in hand_landmarks.landmark])
                
                # *** Centering/Normalization Step ***
                # Subtract the wrist coordinates (0th landmark) from all other points
                wrist_coords = keypoints_raw[0]
                normalized_keypoints = keypoints_raw - wrist_coords
                
                # Flatten and Predict
                X_predict = normalized_keypoints.flatten().reshape(1, -1)
                
                # Prediction is instant (First Guess)
                final_display_text = model.predict(X_predict)[0]

    except Exception:
        pass

    # 2. Display Output
    
    cv2.rectangle(image, (0, 0), (640, 60), (0, 0, 0), -1) 
    cv2.putText(image, final_display_text, (15, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
    
    cv2.imshow('Word Recognizer - INSTANT', image)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()