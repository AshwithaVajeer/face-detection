import cv2
import tkinter as tk
from PIL import Image, ImageTk

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Open webcam
cap = cv2.VideoCapture(0)

# GUI window
root = tk.Tk()
root.title("Face Detection App")
root.geometry("800x650")
root.configure(bg="#f5f7fa")
root.resizable(False, False)

title = tk.Label(
    root,
    text="AI Face Detection App",
    font=("Arial", 22, "bold"),
    bg="#f5f7fa"
)
title.pack(pady=10)

video_label = tk.Label(root)
video_label.pack(pady=10)

status_label = tk.Label(
    root,
    text="Detecting faces...",
    font=("Arial", 14),
    bg="#f5f7fa",
    fg="green"
)
status_label.pack(pady=10)


def update_frame():
    ret, frame = cap.read()

    if ret:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(30, 30)
        )

        for (x, y, w, h) in faces:
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                3
            )

        status_label.config(text=f"Faces Detected: {len(faces)}")

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        img = img.resize((720, 480))
        imgtk = ImageTk.PhotoImage(image=img)

        video_label.imgtk = imgtk
        video_label.configure(image=imgtk)

    root.after(10, update_frame)


def on_closing():
    cap.release()
    cv2.destroyAllWindows()
    root.destroy()


root.protocol("WM_DELETE_WINDOW", on_closing)

update_frame()
root.mainloop()