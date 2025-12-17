import cv2
import numpy as np
from picamera2 import Picamera2
import onnxruntime as ort
import time
import os

# ====== Load ONNX Model ======
onnx_model_path = "/home/pani/Desktop/DATASET/best.onnx"  # replace with your actual ONNX path
if not os.path.exists(onnx_model_path):
    raise FileNotFoundError(f"ONNX model not found at {onnx_model_path}")

session = ort.InferenceSession(onnx_model_path, providers=['CPUExecutionProvider'])

# ====== Get input/output names ======
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# ====== Preprocessing ======
def preprocess(frame, input_size=(640, 640)):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, input_size)
    img_norm = img_resized.astype(np.float32) / 255.0
    img_transposed = np.transpose(img_norm, (2, 0, 1))  # CHW
    img_batch = np.expand_dims(img_transposed, axis=0)   # NCHW
    return img_batch

# ====== Postprocessing (YOLO-style output) ======
def postprocess(frame, outputs, conf_thres=0.5):
    outputs = np.array(outputs).squeeze()
    if outputs.ndim == 1:
        outputs = outputs[None, :]  # make it 2D if single detection

    for det in outputs:
        x, y, w, h, conf, cls = det[:6]
        conf = float(conf)  # ensure scalar
        if conf > conf_thres:
            x1, y1 = int(x - w/2), int(y - h/2)
            x2, y2 = int(x + w/2), int(y + h/2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"Pothole {conf:.2f}", (x1, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return frame

# ====== Setup Pi Camera ======
picam2 = Picamera2()
picam2.preview_configuration.main.size = (640, 480)
picam2.preview_configuration.main.format = "RGB888"
picam2.preview_configuration.align()
picam2.configure("preview")
picam2.start()

# ====== Real-time loop ======
prev_time = time.time()
while True:
    frame = picam2.capture_array()

    # Preprocess
    input_tensor = preprocess(frame)

    # Run inference
    outputs = session.run([output_name], {input_name: input_tensor})[0]

    # Postprocess
    annotated_frame = postprocess(frame, outputs)

    # Compute FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time
    cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # Display
    cv2.imshow("Pothole Detection - Pi Camera", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()
