# lung-cancer-detector
Lung Cancer Detector (AI-Based Web Application)

This project is an AI-powered web application designed to assess the risk of lung cancer using user-provided health data and optional lung images. It combines machine learning predictions with heuristic risk analysis to provide a more informative and user-friendly diagnostic support system.

* Key Features

* User Input Interface

Age, smoking status, pack-years

Air pollution exposure (0–10 scale)

Symptoms (persistent cough, breathlessness, etc.)

Optional lung image upload

* Machine Learning Prediction

Classifies risk 

Provides model confidence score

* Heuristic Risk Estimation

Calculates additional risk percentage based on environmental and lifestyle factors

* Explainable Output

Shows estimated causes 

Explains how each factor impacts lung health

* Precautions & Medical Advice

Suggests preventive measures

Recommends consultation with specialists if needed

* What Makes This Project Unique?

Unlike traditional models that only provide predictions, this system:

Combines ML + rule-based heuristic analysis

Provides interpretable insights instead of just labels

Focuses on real-world factors like pollution and symptoms

Designed as a complete end-to-end web application (not just a model)



* Tech Stack

Frontend: HTML, CSS, JavaScript
Backend: Python (Flask)
Machine Learning: Scikit-learn / TensorFlow (depending on your model)
Others: NumPy, Pandas

▶️ How to Run
git clone https://github.com/your-username/lung-cancer-detector.git
cd lung-cancer-detector
python app.py

Then open:
 http://127.0.0.1:5000

