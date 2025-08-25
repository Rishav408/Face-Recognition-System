import cv2
import os
import numpy as np

dataset_path = "dataset/"
recognizer = cv2.face.LBPHFaceRecognizer_create()
face_cascade = cv2.CascadeClassifier("haarcascade/haarcascade_frontalface_default.xml")

faces, labels, label_dict = [], [], {}
label_id = 0
IMG_SIZE = (200, 200)  # Fixed size for all faces

# Read dataset
for person_name in os.listdir(dataset_path):
    person_folder = os.path.join(dataset_path, person_name)
    if not os.path.isdir(person_folder):
        continue
    
    label_dict[label_id] = person_name

    for image_name in os.listdir(person_folder):
        img_path = os.path.join(person_folder, image_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        # Resize to fixed size
        img_resized = cv2.resize(img, IMG_SIZE)

        faces.append(img_resized)
        labels.append(label_id)

    label_id += 1

faces = np.array(faces)
labels = np.array(labels)

print(f"Training on {len(faces)} images of {len(label_dict)} persons...")

recognizer.train(faces, labels)
recognizer.save("trainer/trainer.yml")

# Save label dictionary
np.save("trainer/labels.npy", label_dict)

print("✅ Training complete. Model saved in trainer/")
