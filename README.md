# Python Server with Pretrained Model

This project contains a Python server that loads a pretrained model and provides API endpoints for inference.

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/susmitha2826/chexnet_model.git
cd chexnet_model
````

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate   # On Linux/Mac
venv\Scripts\activate      # On Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the server

If using **FastAPI / Uvicorn**:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

If using **Flask**:

```bash
python app.py
```

## 🧠 Model

The pretrained model is loaded in `model.py`.
Make sure you download or place the model weights in the correct directory (if not already included).

---

## 🛠 Project Structure

```
.
├── app.py          # Main server file
├── model.py        # Model loading and inference logic
├── requirements.txt # Dependencies
├── README.md        # Instructions
└── .gitignore       # Ignored files
```

---

## 📝 Notes

* Python 3.8+ recommended
* Do **not** commit large pretrained model files directly to Git. Use Git LFS or provide a download link instead.

```

