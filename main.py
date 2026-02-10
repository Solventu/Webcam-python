import os
import cv2
import time
import numpy as np
import onnxruntime as ort

YUNET_PATH = "models/face_detection_yunet_2023mar.onnx"
SFACE_PATH = "models/face_recognition_sface_2021dec.onnx"
KNOWN_DIR = "known"

CONF_TH = 0.85
NMS_TH = 0.3
DET_INPUT_SIZE = (640, 640)

SIM_TH = 0.90
FPS_SMOOTH = 0.9

TEMPLATE_112 = np.array([
    [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
    [41.5493, 92.3655], [70.7299, 92.2041]
], dtype=np.float32)

face_detector = cv2.FaceDetectorYN.create(
    model=YUNET_PATH,
    config="",
    input_size=DET_INPUT_SIZE,
    score_threshold=CONF_TH,
    nms_threshold=NMS_TH,
    top_k=5000,
    backend_id=cv2.dnn.DNN_BACKEND_DEFAULT,
    target_id=cv2.dnn.DNN_TARGET_CPU
)

available = ort.get_available_providers()
providers = (["CoreMLExecutionProvider", "CPUExecutionProvider"]
             if "CoreMLExecutionProvider" in available
             else ["CPUExecutionProvider"])

print(f"Recognizer Providers: {providers}")
rec_session = ort.InferenceSession(SFACE_PATH, providers=providers)
rec_in = rec_session.get_inputs()[0].name

def norm12(x: np.ndarray, esp=1e-12) -> np.ndarray:
    x = x.astype(np.float32).ravel()
    return x / (np.linalg.norm(x) + esp)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = norm12(a)
    b = norm12(b)
    return float(np.dot(a, b))


def detect_faces(frame_bgr: np.ndarray):
    height, width, _ = frame_bgr.shape

    face_detector.setInputSize((width, height))

    _, faces = face_detector.detect(frame_bgr)

    if faces is None:
        return []

    return faces


def align_faces(frame_bgr: np.ndarray, landmarks5: np.ndarray):
    M, _ = cv2.estimateAffinePartial2D(landmarks5.astype(np.float32), TEMPLATE_112, method=cv2.LMEDS)
    if M is None:
        return None
    return cv2.warpAffine(frame_bgr, M, (112, 112), flags=cv2.INTER_LINEAR)


def sface_embedding(aligned_bgr_112: np.ndarray):
    rgb = cv2.cvtColor(aligned_bgr_112, cv2.COLOR_BGR2RGB).astype(np.float32)
    x = (rgb / 127.5) - 1.0
    x = np.transpose(x, (2, 0, 1))[None, ...]

    emb = rec_session.run(None, {rec_in: x})[0].squeeze(0)
    return emb.astype(np.float32)

gallery = []
if os.path.isdir(KNOWN_DIR):
    print(f"Loading known faces from '{KNOWN_DIR}'...")
    for fn in os.listdir(KNOWN_DIR):
        if fn.startswith('.'): continue

        path = os.path.join(KNOWN_DIR, fn)
        name, _ = os.path.splitext(fn)
        img = cv2.imread(path)

        if img is None:
            continue

        faces = detect_faces(img)
        if len(faces) == 0:
            print(f" -> No faces found in {fn}.")
            continue

        best_face_idx = np.argmax(faces[:, 14])
        best_face = faces[best_face_idx]

        lm = best_face[4:14].reshape(5, 2)

        aligned = align_faces(img, lm)
        if aligned is None:
            print(f" -> Couldn't align {fn}.")
            continue

        emb = sface_embedding(aligned)
        gallery.append((name, emb))
        print(f" -> Loaded {name}.")
else:
    print(f"Directory '{KNOWN_DIR}' not found. Starting with empty gallery.")

def main():
    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        capture = cv2.VideoCapture(1)
        if not capture.isOpened():
            raise RuntimeError('Could not open webcam.')

    fps = 0.0
    prev = time.time()

    print("Starting video stream. Press 'q' to exit.")

    while True:
        ok, frame = capture.read()
        if not ok:
            break

        now = time.time()
        dt = max(1e-6, now - prev)
        prev = now
        inst = 1.0 / dt
        fps = FPS_SMOOTH * fps + (1 - FPS_SMOOTH) * inst if fps > 0 else inst

        faces = detect_faces(frame)

        for face in faces:
            box = face[0:4].astype(int)
            lm = face[4:14].reshape(5, 2)
            score = face[14]

            l, t, w, h = box
            r = l + w
            b = t + h

            label = "Unknown"
            best_sim = -1.0

            if gallery:
                aligned = align_faces(frame, lm)
                if aligned is not None:
                    emb = sface_embedding(aligned)
                    for name, kemb in gallery:
                        sim = cosine(emb, kemb)
                        if sim > best_sim:
                            best_sim = sim
                            if sim > SIM_TH:
                                label = f"{name} {best_sim:.2f}"

            color = (0, 255, 0) if label != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (l, t), (r, b), color, 2)

            text = f"{label}"
            if best_sim >= 0:
                text += f" ({best_sim:.2f})"

            cv2.putText(frame, text, (l, max(20, t - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            for (x, y) in lm:
                cv2.circle(frame, (int(x), int(y)), 2, (0, 255, 255), -1)

        cv2.putText(frame, f"FPS: {fps:.0f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    capture.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
