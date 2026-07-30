# 🩺 AI Disease Prediction System

> A Machine Learning-powered web application that predicts diseases based on user-selected symptoms using multiple classification algorithms and provides detailed medical recommendations.

<p align="center">
  <img src="screenshots/home.png" alt="Home Page" width="850">
</p>

---

## 📖 Overview

The **AI Disease Prediction System** is an intelligent healthcare application that predicts the most probable disease based on symptoms entered by the user.

The system leverages multiple Machine Learning algorithms to provide accurate disease predictions along with useful information such as:

- 🩺 Predicted Disease
- 📊 Prediction Confidence
- 💊 Recommended Precautions
- 🍎 Diet Suggestions
- 💪 Workout Recommendations
- 👨‍⚕️ Medical Description

The project aims to assist users in obtaining preliminary health insights while encouraging consultation with healthcare professionals.

---

# ✨ Features

- 🔍 Disease prediction from user symptoms
- 🤖 Multiple Machine Learning models
- 📈 High prediction accuracy
- 💊 Personalized precaution suggestions
- 🥗 Diet recommendations
- 🏃 Workout recommendations
- 📖 Disease description
- 🌐 Interactive Flask web application
- 💾 SQLite database integration
- 📊 Clean and user-friendly interface

---

# 🧠 Machine Learning Models Used

The project implements multiple supervised learning algorithms:

- Random Forest Classifier
- Support Vector Machine (SVM)
- Naive Bayes
- K-Nearest Neighbors (KNN)

The best-performing model is used for prediction after evaluation on the processed symptom dataset.

---

# 🛠️ Tech Stack

### Programming Language

- Python

### Machine Learning

- Scikit-learn
- NumPy
- Pandas

### Backend

- Flask

### Frontend

- HTML5
- CSS3
- JavaScript

### Database

- SQLite

### Other Libraries

- Joblib
- Pickle

---

# 📂 Project Structure

```
AI-Disease-Prediction-System
│
├── app.py
├── config.py
├── requirements.txt
├── README.md
│
├── data/
├── database/
├── ml/
├── models/
├── static/
├── templates/
├── screenshots/
│
└── processed_binary_symptoms_final.csv
```

---

# 🚀 Installation

## Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/AI-Disease-Prediction-System.git

cd AI-Disease-Prediction-System
```

---

## Create Virtual Environment

Windows

```bash
python -m venv venv
```

Activate

```bash
venv\Scripts\activate
```

Linux/Mac

```bash
python3 -m venv venv

source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run Application

```bash
python app.py
```

Open your browser and visit

```
http://127.0.0.1:5000
```

---

# 📊 Dataset

The project uses a processed disease-symptom dataset containing:

- Diseases
- Symptoms
- Binary symptom encoding
- Medical descriptions
- Precautions
- Diet plans
- Workout recommendations

The dataset is preprocessed before training the machine learning models.

---

# 📷 Screenshots

## Home Page

```
screenshots/home.png
```

---

## Symptom Selection

```
screenshots/prediction.png
```

---

## Prediction Result

```
screenshots/result.png
```

---

# 🔄 Workflow

```text
User Symptoms
      │
      ▼
Data Preprocessing
      │
      ▼
Machine Learning Model
      │
      ▼
Disease Prediction
      │
      ▼
Precautions + Description
      │
      ▼
Display Result
```

---

# 📈 Future Enhancements

- User Authentication
- Doctor Recommendation System
- Medicine Recommendation
- Voice-Based Symptom Input
- AI Chatbot Integration
- Deep Learning Models
- Cloud Deployment
- REST API
- Mobile Application

---

# 💡 Applications

- Preliminary health assessment
- Healthcare assistance
- Medical awareness
- Educational purposes
- Disease prediction research

---

# ⚠️ Disclaimer

This application is intended **only for educational and research purposes**.

It is **not a substitute for professional medical advice, diagnosis, or treatment**. Always consult a qualified healthcare professional for medical concerns.

---

# 🤝 Contributing

Contributions are welcome.

1. Fork the repository
2. Create a new branch

```bash
git checkout -b feature-name
```

3. Commit your changes

```bash
git commit -m "Added new feature"
```

4. Push

```bash
git push origin feature-name
```

5. Create a Pull Request

---

# ⭐ If you found this project useful

Please consider giving this repository a **Star ⭐**.

---

# 👨‍💻 Author

**Samar Pratap**

B.Tech | Indian Institute of Information Technology (IIIT) Allahabad

GitHub: https://github.com/samarpratap664-sys

LinkedIn: https://linkedin.com/in/samar-pratap-357156261

---
