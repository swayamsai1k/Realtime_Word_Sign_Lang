import cv2
import mediapipe as mp
import csv
import numpy as np
import time

# --- Configuration ---
NUM_SAMPLES = 200                    # Increased samples for higher accuracy
WORD_SIGNS = [
    'HELLO', 'THANK_YOU', 'PLEASE', 'SORRY', 'HELP', 
    'STOP', 'YES', 'NO', 'I_LOVE_YOU', 'GOODBYE'
]

# --- MediaPipe Setup ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.6, min_tracking_confidence=0.6)

# --- CSV Setup ---
num_coords = 21
landmarks = []
for val in range(1, num_coords + 1):
    landmarks += [f'x{val}', f'y{val}', f'z{val}']
csv_header = ['class'] + landmarks

# Use the new dataset filename
with open('sign_words_dataset_final.csv', mode='w', newline='') as f:
    csv_writer = csv.writer(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
    csv_writer.writerow(csv_header)

# --- Video Capture and Data Collection Loop ---
cap = cv2.VideoCapture(0)

print("--- STARTING WORD DATA COLLECTION (200 SAMPLES PER WORD) ---")
print("Focus on SHAPE only. Position in the frame does NOT matter now.")

for word in WORD_SIGNS:
    print(f"\nStarting collection for sign: **{word}**. Samples: {NUM_SAMPLES}")
    count = 0

    for i in range(3, 0, -1):
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        cv2.putText(frame, f'Get Ready for {word} in {i}', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imshow('Data Collector Feed', frame)
        cv2.waitKey(1000)

    while cap.isOpened() and count < NUM_SAMPLES:
        ret, frame = cap.read()
        if not ret: continue

        frame = cv2.flip(frame, 1)
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = hands.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        cv2.putText(image, f'COLLECTING: {word}', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(image, f'Count: {count}/{NUM_SAMPLES}', (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(image, 'PRESS "S" TO CAPTURE', (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

        hand_detected = False
        try:
            if results.multi_hand_landmarks:
                hand_detected = True
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        except Exception:
            pass
        
        cv2.imshow('Data Collector Feed', image)

        key = cv2.waitKey(10) & 0xFF
        
        if key == ord('s'):
            if hand_detected:
                try:
                    keypoints_raw = np.array([[res.x, res.y, res.z] for res in results.multi_hand_landmarks[0].landmark])
                    
                    # *** NEW: Centering/Normalization Step ***
                    # Subtract the wrist coordinates (0th landmark) from all other points
                    wrist_coords = keypoints_raw[0]
                    normalized_keypoints = keypoints_raw - wrist_coords
                    
                    row = [word] + normalized_keypoints.flatten().tolist()
                    
                    # Use the new dataset filename
                    with open('sign_words_dataset_final.csv', mode='a', newline='') as f:
                        csv_writer = csv.writer(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
                        csv_writer.writerow(row)
                    
                    count += 1
                    
                    cv2.putText(image, 'CAPTURED!', (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.imshow('Data Collector Feed', image)
                    cv2.waitKey(300) 

                except Exception:
                    pass

            else:
                print("No hand detected. Cannot capture.")

        if key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print("Word data collection complete. File saved as sign_words_dataset_final.csv")