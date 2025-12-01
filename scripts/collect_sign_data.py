import cv2, csv, os, time
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                       min_detection_confidence=0.7, min_tracking_confidence=0.6)
mp_draw = mp.solutions.drawing_utils

KEY2LABEL = {
    ord('h'): "HELLO",
    ord('i'): "HI",
    ord('w'): "WHAT_IS_THIS",
    ord('c'): "CALORIES",
    ord('r'): "READ_LABEL",
}

os.makedirs("data/signs", exist_ok=True)
cap = cv2.VideoCapture(0)
current_label = None
writer = None

print("Press h/i/w/c/r to choose a label. SPACE to stop recording, q to quit.")

while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for lm in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

    cv2.putText(frame, f"Label: {current_label or '-'}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1,(0,255,0),2)
    cv2.imshow("Collect Signs", frame)

    k = cv2.waitKey(1) & 0xFF
    if k in KEY2LABEL:
        current_label = KEY2LABEL[k]
        ts = int(time.time())
        csv_path = f"data/signs/{current_label}_{ts}.csv"
        writer = csv.writer(open(csv_path, "w", newline=""))
        header = [f"{i}_{c}" for i in range(21) for c in ("x","y","z")] + ["label"]
        writer.writerow(header)
        print(f"Recording '{current_label}' -> {csv_path}")
    elif k == ord(' '):
        current_label = None
        writer = None
        print("Stopped recording.")
    elif k == ord('q'):
        break

    if writer and result.multi_hand_landmarks:
        lm = result.multi_hand_landmarks[0].landmark
        wx, wy, wz = lm[0].x, lm[0].y, lm[0].z
        row = []
        for j in range(21):
            row += [lm[j].x - wx, lm[j].y - wy, lm[j].z - wz]
        row += [current_label]
        writer.writerow(row)

cap.release()
cv2.destroyAllWindows()
