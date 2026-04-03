import cv2
import mediapipe as mp

mp_face = mp.solutions.face_detection.FaceDetection(0.6)

def extract_face(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = mp_face.process(rgb)

    if not results.detections:
        return None

    h, w, _ = frame.shape
    bbox = results.detections[0].location_data.relative_bounding_box
    x1, y1 = int(bbox.xmin*w), int(bbox.ymin*h)
    x2, y2 = int((bbox.xmin+bbox.width)*w), int((bbox.ymin+bbox.height)*h)

    face = frame[y1:y2, x1:x2]
    return cv2.resize(face, (224,224))
