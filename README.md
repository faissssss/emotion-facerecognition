# Face Emotion Recognition

A real-time face emotion recognition system using Deep Learning (CNN) and OpenCV.

## Features
- **Data Collection**: Capture your own facial expressions to create a custom dataset.
- **Model Training**: Train a Convolutional Neural Network (CNN) with Data Augmentation and Learning Rate Scheduling for high accuracy.
- **Real-time Inference**: Detect emotions live via webcam using a Streamlit web application.

## Project Structure
- `data/`: Stores collected image data (`data.csv`).
- `models/`: Stores the trained model (`emotion_model.h5`).
- `notebooks/`: Jupyter notebooks for data collection and model training.
- `src/`: Source code for data collection, inference, and the web app.

## Setup

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/faissssss/emotion-facerecognition.git
    cd emotion-facerecognition
    ```

2.  **Create a Virtual Environment (Recommended):**
    ```bash
    python -m venv .venv
    .venv\Scripts\activate  # On Windows
    # source .venv/bin/activate  # On macOS/Linux
    ```

3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### 1. Data Collection
To create your own dataset:
1.  Open `notebooks/01_data_collection.ipynb` or run the script:
    ```bash
    python src/data_collection.py
    ```
2.  Follow the on-screen instructions to capture images for different emotions.

### 2. Model Training
To train the model:
1.  Open `notebooks/model_training.ipynb`.
2.  Run all cells. The model will be saved to `models/emotion_model.h5`.

### 3. Real-time Demo
To run the web application:
```bash
streamlit run src/app.py
```
This will open a new tab in your browser. Click "Start Webcam" to begin emotion detection.

## Requirements
- Python 3.12
- TensorFlow
- OpenCV
- MediaPipe
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
