import cv2
import time

def main():
    capture = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

    if not capture.isOpened():
        raise RuntimeError('Could not open webcam.')

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    previous_time = 0

    while True:
        ok, frame = capture.read()

        if not ok:
            break

        current_time = time.time()
        fps = 1 / (current_time - previous_time)
        previous_time = current_time

        cv2.putText(frame, f"FPS: {int(fps)}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow('Webcam', frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

    capture.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()