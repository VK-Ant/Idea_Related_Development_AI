import cv2
import mediapipe as mp
import numpy as np
import os
import datetime
from PIL import Image
import google.generativeai as genai

# Configure Gemini AI
genai.configure(api_key='AIzaSyDJFOcxnIr32GyRlMOgeKHBCVFQrbUXrqM')  # Replace with your actual API key
model = genai.GenerativeModel('gemini-1.5-flash-latest')

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

# Initialize OpenCV video capture
cap = cv2.VideoCapture(0)

# Set reduced frame size
frame_width, frame_height = 320, 240

# Create frames
canvas = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
display_frame = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
output_frame = np.zeros((frame_height, frame_width * 2, 3), dtype=np.uint8)

# Initialize variables for tracking
prev_x, prev_y = 0, 0
writing = False

# Define smoothing factor
alpha = 0.5

# Initialize smoothed coordinates
smoothed_x, smoothed_y = 0, 0

def save_picture():
    if not os.path.exists('saved_writings'):
        os.makedirs('saved_writings')
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"saved_writings/writing_{timestamp}.png"
    cv2.imwrite(filename, canvas)
    print(f"Picture saved as {filename}")
    return filename

def get_gemini_response(image_path):
    img = Image.open(image_path)
    response = model.generate_content(["What do you see in this image and what is the output of this maths and describe the result as well?", img])
    return response.text

def wrap_text(text, max_width, font, font_scale, thickness):
    words = text.split()
    lines = []
    current_line = []
    for word in words:
        if cv2.getTextSize(' '.join(current_line + [word]), font, font_scale, thickness)[0][0] <= max_width:
            current_line.append(word)
        else:
            lines.append(' '.join(current_line))
            current_line = [word]
    lines.append(' '.join(current_line))
    return lines

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (frame_width, frame_height))
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    display_frame.fill(0)
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style())

            index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            x, y = int(index_finger_tip.x * frame_width), int(index_finger_tip.y * frame_height)

            # Apply smoothing
            smoothed_x = alpha * x + (1 - alpha) * smoothed_x
            smoothed_y = alpha * y + (1 - alpha) * smoothed_y

            if index_finger_tip.y < hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP].y:
                if not writing:
                    writing = True
                    prev_x, prev_y = smoothed_x, smoothed_y
                else:
                    cv2.line(canvas, (int(prev_x), int(prev_y)), (int(smoothed_x), int(smoothed_y)), (255, 255, 255), 2)
                    prev_x, prev_y = smoothed_x, smoothed_y
            else:
                writing = False

    cv2.rectangle(display_frame, (10, 10), (frame_width-10, frame_height-10), (0, 255, 0), 2)
    display_frame[10:frame_height-10, 10:frame_width-10] = canvas[10:frame_height-10, 10:frame_width-10]
    cv2.putText(display_frame, "Write here", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, "p:analyze c:clear q:quit", (10, frame_height-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    # Create a horizontal stack of gesture input and writing output
    top_frames = np.hstack((frame, display_frame))
    
    # Stack the output frame vertically below the top frames
    full_display = np.vstack((top_frames, output_frame))
    
    # Display the full stack
    cv2.imshow('VK: GENAI VIRTUAL BOARD WITH LLM RESPONSE', full_display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas.fill(0)
    elif key == ord('p'):
        saved_file = save_picture()
        gemini_response = get_gemini_response(saved_file)
        print(gemini_response)
        
        # Clear the output frame
        output_frame.fill(0)
        
        # Wrap and render the Gemini response on the output frame
        wrapped_text = wrap_text(gemini_response, output_frame.shape[1] - 20, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y_offset = 30
        for line in wrapped_text:
            cv2.putText(output_frame, line, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 25

cap.release()
cv2.destroyAllWindows()
hands.close()
