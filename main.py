import cv2
import mediapipe as mp
import numpy as np

# Configuration
COLOR = (0, 255, 0)
mp_face_detection = mp.solutions.face_detection

# Initialize the face detection model outside the loop for better performance
face_detector = mp_face_detection.FaceDetection(min_detection_confidence=0.5)

def get_face_coordinates(image):
    """Detects faces and returns coordinates."""
    height, width, _ = image.shape
    coordinates = []
    
    results = face_detector.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    if results.detections:
        for detection in results.detections:
            bboxC = detection.location_data.relative_bounding_box
            origin_x = int(bboxC.xmin * width)
            origin_y = int(bboxC.ymin * height)
            bbox_width = int(bboxC.width * width)
            bbox_height = int(bboxC.height * height)

            # Boundary checks
            origin_x = max(0, min(origin_x, width - 1))
            origin_y = max(0, min(origin_y, height - 1))
            bbox_width = max(0, min(bbox_width, width - origin_x))
            bbox_height = max(0, min(bbox_height, height - origin_y))

            coordinates.append((origin_x, origin_y, bbox_width, bbox_height))
            
    return coordinates

def apply_filter_to_face(frame, face_coordinates, filter_type):
    """Applies selected image processing filter to detected face regions."""
    output = frame.copy()
    for (x, y, w, h) in face_coordinates:
        face_roi = output[y:y+h, x:x+w]
        
        if face_roi.size == 0: continue

        if filter_type == "mean":
            face_roi = cv2.blur(face_roi, (15, 15))
        elif filter_type == "median":
            face_roi = cv2.medianBlur(face_roi, 15)
        elif filter_type == "gauss":
            face_roi = cv2.GaussianBlur(face_roi, (15, 15), 0)
        elif filter_type == "sobel":
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            face_roi = cv2.merge([cv2.convertScaleAbs(sobelx)]*3)
        elif filter_type == "prewitt":
            kernelx = np.array([[-1,0,1],[-1,0,1],[-1,0,1]])
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            prewittx = cv2.filter2D(gray, -1, kernelx)
            face_roi = cv2.merge([prewittx]*3)
        elif filter_type == "laplacian":
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            lap = cv2.Laplacian(gray, cv2.CV_64F)
            face_roi = cv2.merge([cv2.convertScaleAbs(lap)]*3)
        elif filter_type == "blur_max":
            face_roi = cv2.GaussianBlur(face_roi, (51, 51), 0)

        output[y:y+h, x:x+w] = face_roi
    return output

def main():
    cap = cv2.VideoCapture(0)
    current_filter = None
    
    print("Press 1-7 to select filters, 'C' to clear, 'Q' to quit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        face_coords = get_face_coordinates(frame)
        
        # Apply filter if one is selected
        display_frame = frame.copy()
        if current_filter:
            display_frame = apply_filter_to_face(frame, face_coords, current_filter)

        # Draw bounding boxes on the filtered frame
        for (x, y, w, h) in face_coords:
            cv2.rectangle(display_frame, (x, y), (x+w, y+h), COLOR, 2)

        cv2.imshow("Real-Time Face Filters", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            current_filter = None
        elif key in [ord(str(i)) for i in range(1, 8)]:
            filter_map = {
                "1": "mean", "2": "median", "3": "gauss",
                "4": "sobel", "5": "prewitt", "6": "laplacian", "7": "blur_max"
            }
            current_filter = filter_map[chr(key)]

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
