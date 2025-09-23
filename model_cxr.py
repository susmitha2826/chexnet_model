# model.py
import io
from typing import Dict, List
import numpy as np
from PIL import Image
import torch
import torchxrayvision as xrv

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load DenseNet model from TorchXRayVision
# Optional: if you have a local checkpoint, you can load with torch.load("model_xrv.pt")
CXR_MODEL = xrv.models.DenseNet(weights="densenet121-res224-all")
CXR_MODEL = CXR_MODEL.to(DEVICE).eval()
CXR_LABELS: List[str] = list(CXR_MODEL.pathologies)


def load_image(file_bytes: bytes) -> np.ndarray:
    """Load image, convert to grayscale, center-crop to square, resize to 224x224."""
    img = Image.open(io.BytesIO(file_bytes)).convert("L")
    w, h = img.size
    min_dim = min(w, h)
    left = (w - min_dim) // 2
    top = (h - min_dim) // 2
    img = img.crop((left, top, left + min_dim, top + min_dim))
    img = img.resize((224, 224))
    return np.array(img, dtype=np.float32)


def to_tensor(img_np: np.ndarray) -> torch.Tensor:
    """Convert image to torch tensor normalized to [0,1]."""
    return torch.from_numpy(img_np).unsqueeze(0).unsqueeze(0).float() / 255.0


def infer_cxr(img_np: np.ndarray) -> Dict[str, float]:
    """Run inference on the CXR image and return probabilities."""
    t = to_tensor(img_np).to(DEVICE)
    with torch.no_grad():
        out = CXR_MODEL(t)
        probs = torch.sigmoid(out).cpu().numpy()[0]
    return {CXR_LABELS[i]: float(probs[i]) for i in range(len(CXR_LABELS))}
