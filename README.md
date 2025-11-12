---

# Cooking_Master_Hackathon-2025

This project is designed for **AI Cooking Master inference using ONNX**, supporting `onnxruntime` and `OpenCV` for video processing and cooking-action inference.

---

## Environment Dependencies

Ensure that the following dependencies are installed:

| Package Name      | Version     |
| ----------------- | ----------- |
| **numpy**         | `1.26.4`    |
| **numpy-base**    | `1.26.4`    |
| **onnxruntime**   | `1.19.2`    |
| **opencv-python** | `4.11.0.86` |
| **pytorch**       | `2.5.1`     |
| **pytorch-cuda**  | `12.4`      |
| **pytorch-mutex** | `1.0`       |
| **torchaudio**    | `2.5.1`     |
| **torchvision**   | `0.20.1`    |

---

## Running Inference

### Using ONNX for Inference

```bash
cd inference_version_1
python inference.py --use_onnx --weightspath checkpoints/best_model_simple.onnx
```

### Example Test Video

A sample test video (`test.mp4`) can be downloaded from Google Drive:
[https://drive.google.com/file/d/1CxP_4ccJAog4YoH2VNhYMoFWNcBPdVWJ/view?usp=sharing](https://drive.google.com/file/d/1CxP_4ccJAog4YoH2VNhYMoFWNcBPdVWJ/view?usp=sharing)

After downloading, please place it under:

```
inference_version_1/test/test.mp4
```

Then you can run:

```bash
python inference.py --use_onnx --input test/test.mp4
```

---

## Contact Information

* **Author**: Kai-Yu Lu
* **Email**: [lu.kaiy@northeastern.edu](mailto:lu.kaiy@northeastern.edu)
* **GitHub**: [https://github.com/K-YLMike](https://github.com/K-YLMike)

---

