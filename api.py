from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import torch
from torchvision import transforms
from PIL import Image
import io

# Import your architecture
from src.model import SimpleCNN

# 1. Initialize App
app = FastAPI()

# 2. Setup CORS (Allows the browser to talk to the backend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict this to your domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Load Model (ONCE at startup)
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = SimpleCNN()
try:
    # Load weights
    model.load_state_dict(torch.load("models/best_model.pth", map_location=DEVICE))
    model.to(DEVICE)
    model.eval()  # Freeze layers like Dropout/BatchNorm
    print("Model loaded successfully.")
except FileNotFoundError:
    print("Error: models/best_model.pth not found. Train the model first!")

# 4. Define Transform (Must match training exactly)
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # A. Read Image Bytes
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data)).convert('L')
    image.resize((64, 64)).save("debug_view.jpg")

    # B. Preprocess
    tensor = transform(image).unsqueeze(0).to(DEVICE)  # Add batch dimension -> (1, 3, 64, 64)

    # C. Inference
    with torch.no_grad():
        outputs = model(tensor)
        # Get probabilities using Softmax
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted_class = torch.max(probabilities, 1)

    return {
        "digit": int(predicted_class.item()),
        "confidence": float(confidence.item())
    }


# 5. Serve a simple frontend (Optional but convenient)
@app.get("/")
async def main():
    with open("index.html", "r") as f:
        return HTMLResponse(content=f.read())