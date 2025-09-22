import torch
import torchvision.transforms as transforms
from torchvision.models import densenet121
from collections import OrderedDict

DISEASES = [
    'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass',
    'Nodule', 'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema',
    'Emphysema', 'Fibrosis', 'Pleural_Thickening', 'Hernia'
]

def load_model():
    # Build DenseNet-121 backbone
    model = densenet121(pretrained=False)
    model.classifier = torch.nn.Linear(1024, 14)

    # Load checkpoint
    checkpoint = torch.load("pretrained/model.pth.tar", map_location="cpu")
    state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint

    # Fix "module." prefix issue
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k.replace("module.", "")
        new_state_dict[name] = v

    model.load_state_dict(new_state_dict, strict=False)
    model.eval()
    return model

def preprocess(pil_image):
    # 🔥 Ensure RGB (grayscale images → RGB 3 channels)
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    return transform(pil_image).unsqueeze(0)  # add batch dimension


def predict(model, pil_image):
    img_tensor = preprocess(pil_image)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.sigmoid(outputs).squeeze().tolist()

    return dict(zip(DISEASES, [round(float(p), 3) for p in probs]))
