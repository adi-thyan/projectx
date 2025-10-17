import cv2
import face_recognition
import os
import numpy as np
from datetime import datetime

# --- 1. Load Known Faces and Encodings ---

# Path to the directory containing images of known students
path = 'student_images'
images = []
classNames = []
myList = os.listdir(path)

# Loop through each student's folder
for cl in myList:
    # Skip hidden files like .DS_Store
    if not cl.startswith('.'):
        curImg = cv2.imread(f'{path}/{cl}/{os.listdir(f"{path}/{cl}")[0]}')
        images.append(curImg)
        classNames.append(os.path.splitext(cl)[0])

print("Known student names:", classNames)

def findEncodings(images):
    """Converts a list of images into a list of face encodings."""
    encodeList = []
    for img in images:
        # Convert image from BGR (OpenCV default) to RGB (face_recognition default)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # Find the encoding
        encode = face_recognition.face_encodings(img)[0]
        encodeList.append(encode)
    return encodeList

known_encode_list = findEncodings(images)
print('Encoding Complete')

# --- 2. Function to Mark Attendance ---

def markAttendance(name):
    """Records attendance in a CSV file if the student is not already marked."""
    with open('Attendance.csv', 'r+') as f:
        myDataList = f.readlines()
        nameList = []
        for line in myDataList:
            entry = line.split(',')
            nameList.append(entry[0])
        
        # Check if the student has already been marked present
        if name not in nameList:
            now = datetime.now()
            dtString = now.strftime('%H:%M:%S')
            f.writelines(f'\n{name},{dtString}')

# Create the initial attendance file if it doesn't exist
if not os.path.exists('Attendance.csv'):
    with open('Attendance.csv', 'w') as f:
        f.writelines('Name,Time')

# --- 3. Start Webcam and Recognize Faces ---

# Use 0 for the default webcam
cap = cv2.VideoCapture(0)

while True:
    # Read a frame from the webcam
    success, img = cap.read()
    if not success:
        break

    # Resize image for faster processing (optional)
    imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    # Find face locations and encodings in the current frame
    facesCurFrame = face_recognition.face_locations(imgS)
    encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

    # Loop through all faces found in the current frame
    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
        # Compare the detected face with known faces
        matches = face_recognition.compare_faces(known_encode_list, encodeFace)
        faceDis = face_recognition.face_distance(known_encode_list, encodeFace)
        
        # Find the best match (lowest distance)
        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:
            name = classNames[matchIndex].upper()
            
            # Draw a rectangle around the face
            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4 # Scale back up
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
            cv2.putText(img, name, (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)
            
            # Mark attendance
            markAttendance(name)
        else:
             # If face is not recognized, label as 'UNKNOWN'
            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 0, 255), cv2.FILLED)
            cv2.putText(img, 'UNKNOWN', (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)


    # Display the resulting image
    cv2.imshow('Webcam', img)

    # Press 'q' to quit the program
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close windows
cap.release()
cv2.destroyAllWindows()