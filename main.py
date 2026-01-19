import cv2
import mediapipe as mp
import numpy as np
from rembg import remove

# --- 1. AI BACKGROUND REMOVAL ---
def get_clean_ball(path):
    print("AI is stripping background from Tennis Ball...")
    try:
        with open(path, 'rb') as i:
            input_data = i.read()
            output_data = remove(input_data)
            nparr = np.frombuffer(output_data, np.uint8)
            return cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
    except Exception as e:
        print(f"Image error: {e}. Using fallback.")
        fallback = np.zeros((100, 100, 4), dtype=np.uint8)
        cv2.circle(fallback, (50, 50), 45, (0, 255, 0, 255), -1)
        return fallback

ball_img_raw = get_clean_ball('Tennis Ball.png')
ball_size = 80
ball_img = cv2.resize(ball_img_raw, (ball_size, ball_size))

# --- 2. INITIALIZE MEDIAPIPE ---
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hand_landmark_style = mp_draw.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2)
hand_connection_style = mp_draw.DrawingSpec(color=(255, 255, 255), thickness=1)

hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# --- 3. PHYSICS FOR HIGH BOUNCE ---
pos = np.array([320.0, 50.0])  # Start higher up
vel = np.array([5.0, 0.0])     # Drop from rest
gravity = 1.5                  # Stronger pull
bounciness = 0.95              # 95% energy return (very high bounce)
is_frozen = False 

def apply_ball(frame, x, y):
    h, w, _ = frame.shape
    x, y = int(x), int(y)
    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + ball_size, w), min(y + ball_size, h)
    if x1 >= x2 or y1 >= y2: return frame
    roi = frame[y1:y2, x1:x2]
    ball_x1, ball_y1 = x1 - x, y1 - y
    ball_x2, ball_y2 = ball_x1 + (x2 - x1), ball_y1 + (y2 - y1)
    ball_crop = ball_img[ball_y1:ball_y2, ball_x1:ball_x2]
    ball_bgr = ball_crop[:, :, :3]
    ball_mask = (ball_crop[:, :, 3] / 255.0)[:, :, np.newaxis]
    frame[y1:y2, x1:x2] = (roi * (1 - ball_mask) + ball_bgr * ball_mask).astype(np.uint8)
    return frame

cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success: break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    # --- 4. GESTURE & FIST DETECTION ---
    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS,
                                 hand_landmark_style, hand_connection_style)
            
            lms = hand_lms.landmark
            tips = [8, 12, 16, 20] 
            dist_to_wrist = np.mean([np.linalg.norm(np.array([lms[t].x, lms[t].y]) - np.array([lms[0].x, lms[0].y])) for t in tips])
            
            if dist_to_wrist < 0.15: # FIST DETECTED
                is_frozen = True
                vel = np.array([0.0, 0.0])
                pos[0] = int(lms[9].x * w) - ball_size // 2
                pos[1] = int(lms[9].y * h) - ball_size // 2
            else:
                is_frozen = False

            # Interaction Logic (when hand is open)
            if not is_frozen:
                tip = lms[8]
                ix, iy = int(tip.x * w), int(tip.y * h)
                ball_center = pos + (ball_size / 2)
                dist_to_ball = np.linalg.norm(ball_center - np.array([ix, iy]))

                if dist_to_ball < (ball_size / 2) + 30:
                    if iy < ball_center[1]: # Slap down
                        vel[1] = abs(vel[1]) + 20
                        pos[1] = iy + 5
                    else: # Kick up
                        vel[1] = -abs(vel[1]) - 20
                        pos[1] = iy - ball_size - 5

    # --- 5. HIGH-QUALITY BOUNCE PHYSICS ---
    if not is_frozen:
        vel[1] += gravity
        pos += vel

        # Wall Bounces
        if pos[0] <= 0 or pos[0] >= w - ball_size:
            vel[0] *= -1
            pos[0] = np.clip(pos[0], 0, w - ball_size)

        # Ceiling Bounce
        if pos[1] <= 0:
            vel[1] *= -1
            pos[1] = 0

        # FLOOR BOUNCE (The "Bounces Off Well" Part)
        if pos[1] >= h - ball_size:
            pos[1] = h - ball_size
            # Reverse and apply bounciness
            vel[1] = -vel[1] * bounciness
            
            # Anti-Sticking: If bounce is too weak, give it a tiny boost
            # so it doesn't just sit on the floor
            if abs(vel[1]) < 5 and abs(vel[1]) > 0.1:
                vel[1] = -8.0 

    # --- 6. RENDER ---
    frame = apply_ball(frame, pos[0], pos[1])
    cv2.imshow('High-Bounce Neural Ball', frame)
    if cv2.waitKey(1) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()