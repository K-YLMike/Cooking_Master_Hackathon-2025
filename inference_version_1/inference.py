import os
import torch
import numpy as np
import cv2
import argparse
import time  
import glob

ROOT = os.path.dirname(os.path.abspath(__file__))

candidate_step = None       
consecutive_count = 0      
current_step = None        
last_sent_step = None     
last_sent_frame = 0       
COOL_DOWN_FRAMES = 100    

parser = argparse.ArgumentParser('inference images')
parser.add_argument('--inputvideo', type=str, default=ROOT+'/test/test.mp4', help='Path to input video')
parser.add_argument('--outputvideo', type=str, default=ROOT+'/test/demo.mp4', help='Path to output video')
parser.add_argument('--samplefrequency', type=int, default=2, help='Frame sampling frequency (only every Nth frame does inference)')
parser.add_argument('--model_type', type=str, choices=['simple', 'medium', 'complex'], default='simple',
                    help='Choose model type (Only for .pt)')
parser.add_argument('--use_onnx', action='store_true', help='Use ONNX model for inference')
parser.add_argument('--weightspath', type=str, required=True, help='Path to model weights (.pt or .onnx)')
args = parser.parse_args()

# 加载模型
if args.use_onnx:
    import onnxruntime
    session = onnxruntime.InferenceSession(args.weightspath)
    input_name = session.get_inputs()[0].name
    print("Using ONNX model:", args.weightspath)
else:
    model = torch.jit.load(args.weightspath, map_location=torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    model.eval()
    print(f"Loaded PyTorch model from: {args.weightspath}")

with open(ROOT+'/6class_labels.txt', 'r') as f:
    class_names = f.readlines()


frames_dir = "frames_test/"  # CHANGED
frame_paths = sorted(glob.glob(os.path.join(frames_dir, '*.*')))

first_frame = cv2.imread(frames_dir+"1.jpg")
height, width, _ = first_frame.shape


# capin = cv2.VideoCapture(args.inputvideo)
capin = cv2.VideoCapture(0)
if not capin.isOpened():
    print("Error: Unable to open video file")
    exit()

# width = int(capin.get(cv2.CAP_PROP_FRAME_WIDTH))
# height = int(capin.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(capin.get(cv2.CAP_PROP_FPS))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
videoout = cv2.VideoWriter(args.outputvideo, fourcc, fps, (width, height))

clip = []  
i = 0    
frame_index = 0

last_pred = None       
last_confidence = None   

while True:
    retaining, frame_ = capin.read()
    if not retaining:
        break

    if frame_index >= len(frame_paths):
        print("All demo frames have been used.")
        break

    i += 1
    frame_index += 1
    frame =  cv2.imread(frames_dir+str(frame_index)+".jpg")

    if i % args.samplefrequency == 0:
        tmp_ = cv2.resize(frame, (171, 128))
        tmp_ = cv2.cvtColor(tmp_, cv2.COLOR_BGR2RGB)
        tmp_ = tmp_[8:120, 30:142, :]
        tmp = (tmp_ - np.array([[[128.0, 128.0, 128.0]]])) / 128.0
        clip.append(tmp)

        if len(clip) == 60: 
            inputs = np.array(clip).astype(np.float32)
            inputs = np.expand_dims(inputs, axis=0)          
            inputs = np.transpose(inputs, (0, 4, 1, 2, 3))     
            # inputs = torch.from_numpy(inputs)

            if args.use_onnx:
                # ort_inputs = {input_name: inputs.numpy()}
                ort_inputs = {input_name: inputs}
                ort_outs = session.run(None, ort_inputs)
                logits = np.array(ort_outs[0])
                probs = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)
                label = np.argmax(probs)
                current_confidence = probs[0][label]
            else:
                device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
                inputs = inputs.to(device)
                outputs = model(inputs)
                probs = torch.nn.Softmax(dim=1)(outputs)
                label = torch.max(probs, 1)[1].detach().cpu().numpy()[0]
                current_confidence = probs[0][label].item()

            if current_confidence >= 0.8:
                pred_step = class_names[label].strip().split(' ', 1)[1]

                if pred_step == candidate_step:
                    consecutive_count += 1
                else:
                    candidate_step = pred_step
                    consecutive_count = 1

                if consecutive_count >= 10 and candidate_step != current_step:
                    current_step = candidate_step

                    if (current_step != last_sent_step) or ((i - last_sent_frame) > COOL_DOWN_FRAMES):
                        data_to_send = {
                            "recipe_name": "recipe_name_A",
                            "detect_step": current_step,
                            "user_id": 11111111,
                            "time_stamp": str(time.time())
                        }
                        print("==> [INFO] Send to MongoDB:", data_to_send)
                        last_sent_step = current_step
                        last_sent_frame = i

                    consecutive_count = 0

                last_pred = pred_step
                last_confidence = current_confidence

            clip.pop(0)

    if last_pred is not None:
        font_scale = 1.0 if width < 1000 else 2.0
        cv2.putText(frame, last_pred, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), 2)
        cv2.putText(frame, f"Confidence: {last_confidence:.4f}", (50, 170), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), 2)

    videoout.write(frame)
    cv2.imshow('Demo', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

capin.release()
videoout.release()
cv2.destroyAllWindows()
