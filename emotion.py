import cv2
from fer import FER
import tkinter as tk
from tkinter import filedialog

# Initialize emotion detector
detector = FER(mtcnn=True)  # Using MTCNN for better face detection


def detect_emotion_in_image(image_path):
    image = cv2.imread(image_path)

    # Resize image for better detection (keeping aspect ratio)
    height, width = image.shape[:2]
    max_size = 800  # Set max display size
    scale = max_size / max(height, width)

    if scale < 1:
        image = cv2.resize(image, (int(width * scale), int(height * scale)))

    emotions = detector.detect_emotions(image)

    if emotions:
        for emotion in emotions:
            (x, y, w, h) = emotion["box"]
            dominant_emotion, score = max(emotion["emotions"].items(), key=lambda item: item[1])

            # Draw bounding box and label
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(image, f"{dominant_emotion}: {score:.2f}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Display the image with correct scaling
        cv2.imshow("Emotion Detection - Image", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("No face detected in the image.")


def detect_emotion_in_video():
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        emotions = detector.detect_emotions(frame)
        for emotion in emotions:
            (x, y, w, h) = emotion["box"]
            dominant_emotion, score = max(emotion["emotions"].items(), key=lambda item: item[1])

            # Draw bounding box and label
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{dominant_emotion}: {score:.2f}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow('Real-time Emotion Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def select_image():
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    file_path = filedialog.askopenfilename()
    return file_path


# Menu selection
print("Choose an option:")
print("1. Open Video Camera for Real-time Emotion Detection")
print("2. Upload an Image for Emotion Detection")
choice = input("Enter 1 or 2: ").strip()

if choice == "1":
    detect_emotion_in_video()
elif choice == "2":
    file_path = select_image()
    if file_path:
        detect_emotion_in_image(file_path)
    else:
        print("No file selected.")
else:
    print("Invalid choice. Please enter 1 or 2.")
