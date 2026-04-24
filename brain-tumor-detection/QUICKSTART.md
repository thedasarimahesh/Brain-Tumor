# Quick Start Guide

## 1. Install Dependencies

```bash
cd backend
python -m pip install -r requirements.txt
```

## 2. Prepare Dataset

Organize your MRI images:
```
dataset/
├── tumor/          ← Place MRI images WITH tumors here
└── no_tumor/       ← Place healthy brain MRI images here
```

## 3. Train Model

```bash
python train.py
```

## 4. Start Backend Server

```bash
python app.py
```

## 5. Open Frontend

Double-click `frontend/index.html` in your file explorer

Or run a local server:
```bash
cd ../frontend
python -m http.server 8000
```

Then visit: http://localhost:8000

---

**That's it!** Upload an MRI image in the browser to get predictions.
