# 🌱 AgriGuard AI

**Plant disease and pest classification for maize, onion and tomato using a Convolutional Neural Network (CNN).**

AgriGuard AI takes a photo of a plant and predicts one of 30 classes covering diseases, pests, pest activity and healthy plants. The project includes a training notebook (PyTorch), a prediction API (FastAPI) and a web interface (Streamlit).

**Deployed API:** https://agriguard-ai-bli0.onrender.com


## Features

- Classifies 30 conditions across 3 crops
- Image upload or camera capture in the web app
- REST API that returns the predicted class, confidence and top 3 predictions
- Project insights page with per-class precision, recall and F1-score

## Tech Stack

| Component | Tools |
|---|---|
| Model training | PyTorch, torchvision, scikit-learn |
| Data analysis | pandas, NumPy, Matplotlib |
| API | FastAPI, Uvicorn, Pillow |
| Web app | Streamlit, Plotly, Requests |

## How It Works

```
Plant image → Streamlit app → FastAPI /predict → CNN → Prediction and confidence
```

## Dataset

The model was trained on **Category A** of [TOM2024](https://data.mendeley.com/datasets/3d4yg89rtr/1), a tomato, onion and maize image dataset from Burkina Faso. See the [dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11871477/) for details.

| Crop | Images | Classes |
|---|---:|---:|
| Maize | 4,737 | 10 |
| Onion | 3,044 | 6 |
| Tomato | 4,449 | 14 |
| **Total** | **12,230** | **30** |

The classes are highly imbalanced, ranging from 4 images (`Maize_Aphids-P`) to 2,190 images (`Maize_Stripe-D`). All 12,230 images passed an integrity check.

The dataset is not included in this repository. Download it from the link above.

## Model

### Architecture

| Layer | Details | Output shape |
|---|---|---|
| Input | RGB image | 3 × 224 × 224 |
| Convolution 1 | 32 filters, 3×3, padding 1, ReLU | 32 × 224 × 224 |
| Max pooling | 2×2 | 32 × 112 × 112 |
| Convolution 2 | 64 filters, 3×3, padding 1, ELU | 64 × 112 × 112 |
| Max pooling | 2×2 | 64 × 56 × 56 |
| Flatten | | 200,704 |
| Linear | Fully connected | 30 |

### Training Setup

| Setting | Value |
|---|---|
| Split | 80/20, per class, seed 42 |
| Training / test images | 9,782 / 2,448 |
| Input size | 224 × 224 |
| Augmentation | Random horizontal flip, random rotation (15°) |
| Normalization | ImageNet mean and standard deviation |
| Loss function | Cross-entropy |
| Optimizer | Adam (learning rate 0.001) |
| Batch size | 32 |
| Epochs | 3 |

Training loss fell from 2.9845 (epoch 1) to 1.6494 (epoch 2) and 1.4954 (epoch 3).

## Results

| Metric | Score |
|---|---:|
| Test accuracy | 56.99% |
| Test loss | 1.4856 |
| Macro F1-score | 0.36 |
| Weighted F1-score | 0.56 |

| Average | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Macro | 0.38 | 0.36 | 0.36 |
| Weighted | 0.56 | 0.57 | 0.56 |

<details>
<summary><b>Per-class results (all 30 classes)</b></summary>

| Class | Precision | Recall | F1-score | Test images |
|---|---:|---:|---:|---:|
| Maize_Abiotic_disease-D | 0.00 | 0.00 | 0.00 | 15 |
| Maize_Aphids-P | 0.00 | 0.00 | 0.00 | 1 |
| Maize_Curvularia-D | 0.70 | 0.54 | 0.61 | 52 |
| Maize_Healthy_leaf | 0.41 | 0.44 | 0.42 | 117 |
| Maize_Helminthosporiosis-D | 0.46 | 0.59 | 0.52 | 32 |
| Maize_Rust-D | 0.31 | 0.25 | 0.28 | 20 |
| Maize_Spodoptera_frugiperda-P | 0.72 | 0.85 | 0.78 | 120 |
| Maize_Spodotera_frugiperda- A | 0.51 | 0.27 | 0.35 | 123 |
| Maize_Stripe-D | 0.76 | 0.81 | 0.79 | 438 |
| Maize_Virosis-D | 0.27 | 0.13 | 0.18 | 30 |
| Onion_Alternaria_D | 0.54 | 0.18 | 0.28 | 103 |
| Onion_Bulb_blight-D | 0.00 | 0.00 | 0.00 | 6 |
| Onion_Caterpillar-P | 0.67 | 0.76 | 0.71 | 176 |
| Onion_Fusarium-D | 0.54 | 0.65 | 0.59 | 148 |
| Onion_Healthy_leaf | 0.50 | 0.68 | 0.58 | 136 |
| Onion_Virosis-D | 0.72 | 0.44 | 0.55 | 41 |
| Tomato_Bacterial_floundering_d | 0.20 | 0.40 | 0.27 | 50 |
| Tomato_Blossom_end_rot_d | 0.35 | 0.25 | 0.29 | 24 |
| Tomato_Mite_d | 0.30 | 0.32 | 0.31 | 78 |
| Tomato_alternaria_d | 0.06 | 0.02 | 0.02 | 64 |
| Tomato_alternaria_mite_d | 0.00 | 0.00 | 0.00 | 2 |
| Tomato_exces_nitrogen_d | 0.00 | 0.00 | 0.00 | 9 |
| Tomato_fusarium_d | 0.00 | 0.00 | 0.00 | 4 |
| Tomato_healthy_fruit | 0.63 | 0.68 | 0.66 | 110 |
| Tomato_healthy_leaf | 0.56 | 0.53 | 0.54 | 156 |
| Tomato_helicoverpa_armigera_p | 0.49 | 0.38 | 0.42 | 56 |
| Tomato_sunburn_d | 0.78 | 0.70 | 0.74 | 10 |
| Tomato_tomato_late_blight_d | 0.29 | 0.33 | 0.31 | 15 |
| Tomato_tuta_absoluta_p | 0.00 | 0.00 | 0.00 | 4 |
| Tomato_virosis_d | 0.61 | 0.64 | 0.63 | 308 |

Class name suffixes follow the dataset folders: `D`/`d` generally marks a disease or condition, `P`/`p` a pest, and `A` pest activity.

</details>

## Project Structure

```
AgriGuard-AI/
├── api/
│   ├── main.py               # FastAPI application
│   └── model.py              # CNN class definition
├── saved_model/
│   └── agriguard_model.pth   # Trained model and class names
├── images/
│   ├── maize.png
│   ├── onion.png
│   └── tomato.png
├── app.py                    # Streamlit web app
├── CNN_project.ipynb         # Data exploration, training and evaluation
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/AgriGuard-AI.git
cd AgriGuard-AI

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

`requirements.txt`:

```
torch
torchvision
fastapi
uvicorn
python-multipart
pillow
streamlit
requests
pandas
numpy
plotly
matplotlib
scikit-learn
jupyter
```

### 2. Run the API

```bash
cd api
python main.py
```

The API runs at `http://127.0.0.1:8000`, with interactive documentation at `http://127.0.0.1:8000/docs`.

### 3. Run the web app

The app calls the deployed API by default. To use your local API, change this line in `app.py`:

```python
API_URL = "http://127.0.0.1:8000"
```

Then, from the project root, run:

```bash
streamlit run app.py
```

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Confirms the API is running |
| `POST` | `/predict` | Classifies an uploaded image (form field: `file`) |

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict -F "file=@leaf.jpg"
```

Example response (values are illustrative):

```json
{
  "predicted_class": "Maize_Stripe-D",
  "confidence": 82.15,
  "top_predictions": [
    {"class": "Maize_Stripe-D", "confidence": 82.15},
    {"class": "Maize_Virosis-D", "confidence": 9.4},
    {"class": "Maize_Healthy_leaf", "confidence": 3.2}
  ]
}
```

## Retraining the Model

1. Download TOM2024 and extract it.
2. Open `CNN_project.ipynb`.
3. Set `data_path` to your local `CATA-English` folder.
4. Run the cells in order. The notebook creates `TOM2024_dataset.csv`, builds the `TOM2024_ImageFolder` directory, trains and evaluates the model, and saves it to `saved_model/agriguard_model.pth`.

The training loop runs on CPU as written.

## Limitations

- **Class imbalance:** several classes have very few images.
- **Zero-score classes:** seven classes have an F1-score of 0.00.
- **Weak classes despite more data:** `Tomato_alternaria_d` scores 0.02 with 258 training images.
- **No validation set:** only training and test splits are used.
- **Short training:** the model was trained for 3 epochs.
- **No out-of-scope detection:** any uploaded image is assigned to one of the 30 classes.
- **Generalization:** performance on images from other locations, cameras or lighting conditions has not been tested.

## Future Improvements

- Collect more images for underrepresented classes
- Use class-weighted loss or balanced sampling
- Apply transfer learning (e.g. ResNet, EfficientNet, MobileNet)
- Add a validation set, early stopping and longer training
- Try stronger data augmentation
- Show the top 3 predictions in the web app

## Acknowledgements

Thanks to the authors of the [TOM2024 dataset](https://data.mendeley.com/datasets/3d4yg89rtr/1). Please cite their work and follow the dataset's license terms if you use it.
