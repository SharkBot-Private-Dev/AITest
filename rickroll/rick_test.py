import pickle

import face_recognition

with open("rick_images_encodings.pkl", "rb") as f:
    target_encoding = pickle.load(f)

    image_path = input("ImagePath? ")
    unknown_image = face_recognition.load_image_file(image_path)

    unknown_face_locations = face_recognition.face_locations(unknown_image)
    unknown_face_encodings = face_recognition.face_encodings(
        unknown_image, unknown_face_locations
    )

    found_match = False

    for unknown_encoding in unknown_face_encodings:
        results = face_recognition.compare_faces(
            [target_encoding], unknown_encoding, tolerance=0.6
        )

        if results[0]:
            found_match = True
            break

    if found_match:
        print("【○ 本人を発見！】")
    else:
        print("× 含まれていません")
