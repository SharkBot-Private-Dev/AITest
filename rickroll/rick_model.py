import os
import pickle

import face_recognition

IMAGE_DIR = "./rick_images"
SAVE_PATH = "rick_images_encodings.pkl"

known_encodings = []
known_names = []

print("顔画像の特徴量を抽出中...")
for filename in os.listdir(IMAGE_DIR):
    if filename.endswith((".jpg", ".jpeg", ".png")) and filename.startswith(
        "person_frame_"
    ):
        image_path = os.path.join(IMAGE_DIR, filename)

        image = face_recognition.load_image_file(image_path)

        encodings = face_recognition.face_encodings(image)

        if len(encodings) > 0:
            known_encodings.append(encodings[0])
            known_names.append(filename)
        else:
            print(f"顔が検出されませんでした: {filename}")

with open(SAVE_PATH, "wb") as f:
    pickle.dump({"encodings": known_encodings, "names": known_names}, f)

print(f"{len(known_encodings)}枚の顔データを保存しました。")
