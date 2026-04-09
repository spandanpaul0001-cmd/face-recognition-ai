import cv2
import os
import numpy as np

print("App Started")

# Load face detector
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Create dataset folder
if not os.path.exists("dataset"):
    os.mkdir("dataset")

# ---------------- REGISTER ----------------
def register_face():
    name = input("Enter your name: ")
    cap = cv2.VideoCapture(0)

    count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera error")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x,y,w,h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (200,200))

            filename = f"dataset/{name}_{count}.jpg"
            cv2.imwrite(filename, face)
            count += 1

            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

        cv2.imshow("Register (Look at camera - Q to stop)", frame)

        if cv2.waitKey(1) == ord('q') or count >= 40:
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Face Registered!")

# ---------------- TRAIN ----------------
def train_model():
    faces = []
    labels = []
    label_map = {}
    current_id = 0

    for file in os.listdir("dataset"):
        path = os.path.join("dataset", file)
        img = cv2.imread(path, 0)

        if img is None:
            continue

        name = file.split('_')[0]

        if name not in label_map:
            label_map[name] = current_id
            current_id += 1

        label = label_map[name]

        faces.append(img)
        labels.append(label)

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))

    return recognizer, label_map

# ---------------- RECOGNIZE ----------------
def recognize_face():
    recognizer, label_map = train_model()
    name_map = {v:k for k,v in label_map.items()}

    cap = cv2.VideoCapture(0)

    history = []
    final_result = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x,y,w,h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (200,200))

            label, confidence = recognizer.predict(face)

            # stricter threshold
            if confidence < 60:
                current = name_map[label]
            else:
                current = "UNKNOWN"

            # store last frames
            history.append(current)
            if len(history) > 15:
                history.pop(0)

            # majority decision
            if len(history) == 15:
                final = max(set(history), key=history.count)
                freq = history.count(final)

                if freq > 10:
                    if final != "UNKNOWN":
                        final_result = f"{final} - ACCESS GRANTED"
                        color = (0,255,0)
                    else:
                        final_result = "ACCESS DENIED"
                        color = (0,0,255)

                    # show result once
                    cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
                    cv2.putText(frame, final_result, (x,y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                    cv2.imshow("Face Auth", frame)
                    cv2.waitKey(2000)  # show result for 2 sec
                    cap.release()
                    cv2.destroyAllWindows()

                    # PRINT RESULT IN TERMINAL
                    print("\n===== RESULT =====")
                    print(final_result)
                    print("==================\n")

                    return   # 🔙 BACK TO MAIN MENU

            # scanning display
            cv2.rectangle(frame, (x,y), (x+w,y+h), (255,255,0), 2)
            cv2.putText(frame, "SCANNING...", (x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

        cv2.imshow("Face Authentication System", frame)

        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

# ---------------- MAIN MENU ----------------
while True:
    print("\n===== FACE AUTH SYSTEM =====")
    print("1. Register Face")
    print("2. Start Recognition")
    print("3. Exit")

    choice = input("Enter choice: ")

    if choice == '1':
        register_face()
    elif choice == '2':
        recognize_face()
    elif choice == '3':
        print("Exiting...")
        break
    else:
        print("Invalid choice!")