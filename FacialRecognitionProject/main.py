import cv2
import face_recognition
import os
import numpy as np


# -----------------------------------
# 1. Load images from known_faces
# -----------------------------------

def load_images_from_folder(folder):
    images = []
    labels = []

    for person_name in os.listdir(folder):

        person_folder = os.path.join(folder, person_name)

        if os.path.isdir(person_folder):

            for filename in os.listdir(person_folder):

                image_path = os.path.join(person_folder, filename)

                image = cv2.imread(image_path)

                if image is not None:
                    images.append(image)
                    labels.append(person_name)

    return images, labels


# -----------------------------------
# 2. Load known faces
# -----------------------------------

known_faces_dir = "known_faces"

known_images, known_labels = load_images_from_folder(
    known_faces_dir
)

print("Known images:", len(known_images))


# -----------------------------------
# 3. Create face encodings
# -----------------------------------

known_face_encodings = []
known_face_names = []

for image, label in zip(known_images, known_labels):

    # OpenCV uses BGR
    # face_recognition uses RGB
    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    encodings = face_recognition.face_encodings(
        image_rgb
    )

    if encodings:

        known_face_encodings.append(
            encodings[0]
        )

        known_face_names.append(label)

        print("Encoded:", label)

    else:
        print("No face found in image:", label)


# -----------------------------------
# 4. Start webcam
# -----------------------------------

video_capture = cv2.VideoCapture(0)

print("Camera started.")
print("Press Q to quit.")


while True:

    ret, frame = video_capture.read()

    if not ret:
        print("Could not read camera.")
        break


    # Convert BGR → RGB
    rgb_frame = frame[:, :, ::-1]


    # -----------------------------------
    # 5. Detect faces
    # -----------------------------------

    face_locations = face_recognition.face_locations(
        rgb_frame
    )


    # -----------------------------------
    # 6. Create encoding for detected faces
    # -----------------------------------

    face_encodings = face_recognition.face_encodings(
        rgb_frame,
        face_locations
    )


    # -----------------------------------
    # 7. Compare faces
    # -----------------------------------

    for (top, right, bottom, left), face_encoding in zip(
        face_locations,
        face_encodings
    ):

        name = "Unknown"

        if len(known_face_encodings) > 0:

            matches = face_recognition.compare_faces(
                known_face_encodings,
                face_encoding
            )

            face_distances = face_recognition.face_distance(
                known_face_encodings,
                face_encoding
            )

            best_match_index = np.argmin(
                face_distances
            )

            if matches[best_match_index]:
                name = known_face_names[
                    best_match_index
                ]


        # -----------------------------------
        # 8. Draw rectangle
        # -----------------------------------

        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            (0, 0, 255),
            2
        )


        # -----------------------------------
        # 9. Display name
        # -----------------------------------

        cv2.putText(
            frame,
            name,
            (left, bottom + 30),
            cv2.FONT_HERSHEY_DUPLEX,
            1.0,
            (255, 255, 255),
            1
        )


    # -----------------------------------
    # 10. Show camera
    # -----------------------------------

    cv2.imshow(
        "Facial Recognition System",
        frame
    )


    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# -----------------------------------
# 11. Close camera
# -----------------------------------

video_capture.release()
cv2.destroyAllWindows()