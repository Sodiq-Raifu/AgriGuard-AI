
from pathlib import Path
from functools import lru_cache

import torch
from PIL import Image
from torchvision import transforms

from backend.model import Model


# Locate the saved model
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "saved_model" / "agriguard_model.pth"

device = torch.device("cpu")


# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Load the trained model once
@lru_cache(maxsize=1)
def load_model():

    artifact = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    number_of_classes = artifact["number_of_classes"]
    class_names = artifact["class_names"]

    model = Model(number_of_classes)

    model.load_state_dict(artifact["model_state_dict"])

    model.to(device)
    model.eval()

    return model, class_names


# Generate prediction

# Generate top 3 predictions
def predict_image(image):

    model, class_names = load_model()

    image = image.convert("RGB")

    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.inference_mode():

        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        top_probabilities, top_indices = torch.topk(
            probabilities, k=3, dim=1
        )

    results = []

    for probability, index in zip(
        top_probabilities[0], top_indices[0]
    ):

        results.append({
            "class": class_names[index.item()],
            "confidence": probability.item() * 100
        })

    return results
