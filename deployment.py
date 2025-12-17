import cv2
import numpy as np
import onnxruntime as ort
import time
import os

# ====== Load ONNX Model ======
onnx_model_path = "/home/pani/Desktop/DATASET/best.onnx"
if not os.path.exists(onnx_model_path):
    raise FileNotFoundError(f"ONNX model not found at {onnx_model_path}")

session = ort.InferenceSession(onnx_model_path, providers=['CPUExecutionProvider'])

# ====== Get input/output names ======
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# ====== Preprocessing with Letterbox ======
def letterbox_image(image, new_shape=(640, 640), color=(114, 114, 114)):
    h, w = image.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)  # resize ratio
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    img_resized = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img_padded = cv2.copyMakeBorder(
        img_resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=color
    )

    return img_padded, r, (dw, dh)

def preprocess(frame, input_size=(640, 640)):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_letterbox, ratio, dwdh = letterbox_image(img_rgb, input_size)

    img_norm = img_letterbox.astype(np.float32) / 255.0
    img_transposed = np.transpose(img_norm, (2, 0, 1))  # CHW
    img_batch = np.expand_dims(img_transposed, axis=0)  # NCHW
    return img_batch, ratio, dwdh

# ====== Postprocessing with Dimensions ======
def postprocess(frame, outputs, ratio, dwdh, conf_thres=0.5, iou_thres=0.4):
    preds = np.squeeze(outputs)  # shape (5, 8400)
    preds = preds.T              # (8400, 5) -> [x,y,w,h,conf]

    boxes, confidences = [], []

    for det in preds:
        x, y, w, h, conf = det
        if conf > conf_thres:
            # Scale back to original size
            x0 = (x - w / 2 - dwdh[0]) / ratio
            y0 = (y - h / 2 - dwdh[1]) / ratio
            x1 = (x + w / 2 - dwdh[0]) / ratio
            y1 = (y + h / 2 - dwdh[1]) / ratio

            boxes.append([int(x0), int(y0), int(x1 - x0), int(y1 - y0)])
            confidences.append(float(conf))

    # Apply NMS
    idxs = cv2.dnn.NMSBoxes(boxes, confidences, conf_thres, iou_thres)

    if len(idxs) > 0:
        for i in idxs.flatten():
            x, y, w, h = boxes[i]

            #  Show actual confidence from model
            label = f"Pothole {confidences[i]:.2f}"

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Put label above box
            cv2.putText(
                frame, label, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )

            # Show dimensions neatly below the box
            dims = f"{w}x{h}"
            cv2.putText(
                frame, dims, (x, y + h + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2
            )

    return frame

# ====== Video Input ======
video_path = "/home/pani/Desktop/DATASET/pothole1.mp4"
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise RuntimeError(f"Cannot open video file: {video_path}")

# ====== Loop ======
prev_time = time.time()
while True:
    ret, frame = cap.read()
    if not ret:
        print("End of video or failed to read frame.")
        break

    # Preprocess
    input_tensor, ratio, dwdh = preprocess(frame)

    # Inference
    outputs = session.run([output_name], {input_name: input_tensor})[0]

    # Postprocess
    annotated_frame = postprocess(frame, outputs, ratio, dwdh)

    # FPS counter
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time
    cv2.putText(
        annotated_frame, f"FPS: {fps:.1f}", (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
    )

    # Display
    cv2.imshow("Pothole Detection with Dimensions", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
