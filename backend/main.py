
from fastapi import FastAPI, UploadFile, File
from PIL import Image
from torchvision import transforms
import torch
import torch.nn.functional as F
from io import BytesIO
from pathlib import Path
import uvicorn

from model import Model


# Initialize FastAPI
app = FastAPI(
    title="AgriGuard AI API",
    description="Plant disease and pest detection using deep learning",
    version="1.0.0"
)


# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Locate saved model
MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "saved_model"
    / "agriguard_model.pth"
)


# Load model artifact
checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)


# Recreate CNN architecture
model = Model(
    number_of_classes=checkpoint["number_of_classes"]
).to(device)


# Load trained weights
model.load_state_dict(checkpoint["model_state_dict"])

# Set model to evaluation mode
model.eval()


# Retrieve class names
class_names = checkpoint["class_names"]


# Image preprocessing
inference_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Welcome to AgriGuard AI API",
        "status": "API is running"
    }


# Prediction endpoint
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Read uploaded image
    image_data = await file.read()

    image = Image.open(
        BytesIO(image_data)
    ).convert("RGB")

    # Preprocess image
    image_tensor = inference_transform(image)

    # Add batch dimension and move to device
    image_tensor = image_tensor.unsqueeze(0).to(device)

    # Make prediction
    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = F.softmax(outputs, dim=1)

        confidence, predicted_class = torch.max(
            probabilities, dim=1
        )

        top_probabilities, top_indices = torch.topk(
            probabilities, 3, dim=1
        )

    # Get predicted class name
    predicted_label = class_names[predicted_class.item()]

    # Prepare top 3 predictions
    top_predictions = []

    for i in range(3):

        class_index = top_indices[0][i].item()
        probability = top_probabilities[0][i].item()

        top_predictions.append({
            "class": class_names[class_index],
            "confidence": round(probability * 100, 2)
        })

    return {
        "predicted_class": predicted_label,
        "confidence": round(confidence.item() * 100, 2),
        "top_predictions": top_predictions
    }
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)