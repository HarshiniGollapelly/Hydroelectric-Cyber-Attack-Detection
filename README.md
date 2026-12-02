# Detection of Cyber Attacks in Hydroelectric Power Generation Plants

## 📌 Project Overview

Hydroelectric power plants are important components of modern power infrastructure. Cyberattacks targeting power generation systems can disrupt operations, affect equipment reliability, and create potential safety risks.

This project presents a deep learning-based framework for detecting cyberattacks in hydroelectric power generation environments using Long Short-Term Memory (LSTM) networks. It develops and evaluates multiple optimized prediction models and integrates explainable AI, multi-criteria decision-making, and retrieval-based security recommendations.

The framework combines LSTM-based attack detection, optimization techniques, TOPSIS-based model selection, SHAP-based explainability, and a web-based dashboard to support cyberattack detection and risk assessment.

## 🎯 Objectives

- To detect normal and malicious activities in power generation-related cyber-physical systems.
- To develop and evaluate multiple LSTM-based cyberattack detection models.
- To improve model performance using optimization techniques.
- To identify important features influencing cyberattack predictions.
- To evaluate and rank models using multiple performance metrics.
- To generate relevant security recommendations based on detected threats.
- To provide an interactive dashboard for attack detection and risk assessment.

## 📁 Dataset Information

This project uses the **Cyber-Physical Anomaly Detection for DER Systems** dataset obtained from Kaggle.

The dataset represents a power-system-related cyber-physical environment and is used to develop and evaluate the proposed cyberattack detection framework.

**Dataset clarification:** The original dataset is not collected directly from a hydroelectric power plant. It is used as the experimental dataset for the proposed hydroelectric power generation cybersecurity application.

The large raw and processed dataset files are not included in this GitHub repository because of GitHub file-size restrictions. They must be obtained or prepared separately before running the complete training and preprocessing workflows.

## 🏗️ Proposed Methodology

The proposed framework consists of the following modules:

1. **Data Acquisition:** Obtain the cyber-physical anomaly detection dataset for experimental analysis.

2. **Data Preprocessing:** Perform data cleaning, missing-value handling, feature preparation, normalization, and sequence generation.

3. **Model Development:** Develop four LSTM-based prediction models for distinguishing normal and malicious activities.

4. **Hyperparameter Optimization:** Apply Equilibrium Optimizer (EO) and GRU-based optimization strategies to improve model configurations.

5. **Model Evaluation:** Evaluate the models using Accuracy, Precision, Recall, F1-Score, Specificity, Matthews Correlation Coefficient (MCC), and ROC-AUC.

6. **TOPSIS-Based Model Selection:** Apply the Technique for Order Preference by Similarity to Ideal Solution (TOPSIS) to rank models using multiple evaluation metrics.

7. **Explainable AI:** Use SHAP (SHapley Additive exPlanations) to identify important features contributing to model predictions.

8. **RAG-Based Security Recommendations:** Retrieve relevant information and generate security recommendations based on detected threats.

9. **Dashboard Development:** Develop an interactive web interface for CSV upload, attack detection, model comparison, and risk assessment.

## 🧠 Models Implemented

Four primary LSTM-based prediction models are implemented and evaluated.

| S.No. | Model | Description |
|---|---|---|
| 1 | LSTM Baseline | Basic LSTM model for cyberattack detection |
| 2 | EO-Optimized LSTM | LSTM configuration optimized using Equilibrium Optimizer |
| 3 | GRU-Optimized LSTM | LSTM configuration optimized using a GRU-based optimization strategy |
| 4 | GRU-EO-Optimized LSTM | LSTM configuration optimized using combined GRU-based optimization and EO |

**Note:** GRU is used as part of the optimization strategy. The final prediction architecture of the four primary models remains LSTM-based.

## 📊 Model Performance

The following table presents the experimental results obtained on the test dataset.

| Evaluation Metric | LSTM | EO-LSTM | GRU-LSTM | GRU-EO-LSTM |
|---|---:|---:|---:|---:|
| Accuracy | 96.21% | 97.52% | 97.43% | **98.73%** |
| Precision | 95.09% | 96.35% | 97.62% | **99.06%** |
| Recall | 95.89% | 97.78% | 96.20% | **97.90%** |
| F1-Score | 95.49% | 97.06% | 96.91% | **98.47%** |
| Specificity | 96.44% | 97.33% | 98.31% | **99.33%** |
| MCC | 92.22% | 94.92% | 94.71% | **97.39%** |
| ROC-AUC | 99.47% | 99.72% | 99.69% | **99.87%** |

**Best Performing Model:** The GRU-EO-Optimized LSTM achieved the highest accuracy of **98.73%** and ROC-AUC of **99.87%** among the four evaluated models.

*Note: These values represent the experimental results reported for the project's test setup.*

## ✨ Key Features

- Multiple LSTM-based cyberattack detection models.
- Hyperparameter optimization using EO and GRU-based strategies.
- Performance evaluation using multiple classification metrics.
- TOPSIS-based model ranking and selection.
- SHAP-based feature importance and prediction explainability.
- RAG-based security recommendations.
- Interactive web dashboard for CSV-based attack detection.
- Model comparison and risk assessment.
- Backend services for model prediction and analysis.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Optimization | Equilibrium Optimizer, GRU-based optimization |
| Explainable AI | SHAP |
| Model Selection | TOPSIS |
| Recommendation System | Retrieval-Augmented Generation (RAG) |
| Backend | Python, FastAPI (if used by the application) |
| Frontend | HTML, CSS, JavaScript |
| Development Tools | Jupyter Notebook, VS Code |



## 🖥️ Dashboard Screenshots

The project includes an interactive dashboard for dataset analysis, cyberattack prediction, model comparison, explainability, and security recommendations.

### 1. Dashboard Overview
![Dashboard Overview](screenshots/input.jpeg)

### 2. Model Performance Comparison and TOPSIS Ranking
![Model Performance and TOPSIS Ranking](screenshots/input2.jpeg)

### 3. Analysis Summary
![Analysis Summary](screenshots/input3.jpeg)

### 4. SHAP Feature Importance
![SHAP Top 20 Features](screenshots/input4.jpeg)

### 5. RAG-Based Security Recommendations
![RAG Security Recommendations](screenshots/input5.jpeg)

### 6. Recommendations and Deployment Configuration
![Recommendations and Deployment Configuration](screenshots/input6.jpeg)

## 📂 Project Structure

```text
HYDRO_CYBERSECURITY_PROJECT/
│
├── backend/
│   ├── app.py
│   ├── model_service.py
│   ├── preprocessing.py
│   ├── topsis_service.py
│   ├── csv_topsis_service.py
│   └── rolling_topsis_service.py
│
├── code_archive/
│   ├── model3_ddpg/
│   ├── model4_ddpg_eo/
│   ├── model7_ddpg_gru/
│   └── model8_ddpg_gru_eo/
│
├── confusion_matrices/
│
├── data/
│   ├── column_names.txt
│   └── rag_knowledge_base.csv
│
├── frontend/
│   ├── index.html
│   ├── script.js
│   └── style.css
│
├── inference/
│   ├── complete_pipeline.py
│   ├── lstm_inference.py
│   ├── shap_explanation.py
│   ├── topsis_inference.py
│   ├── topsis_model_selection.py
│   └── rag_recommendation.py
│
├── models/
│   ├── 01_lstm_best.keras
│   ├── 02_lstm_eo_best.keras
│   ├── 05_lstm_gru_best.keras
│   ├── 06_lstm_gru_eo_best.keras
│   ├── feature_names_v2.pkl
│   ├── scaler_lstm_260.pkl
│   └── train_medians_lstm_260.pkl
│
├── notebooks/
│   ├── 01_Data_Collection_Preprocessing.ipynb
│   ├── 02_LSTM_BASELINE.ipynb
│   ├── 03_LSTM_EO.ipynb
│   ├── 06_LSTM_GRU.ipynb
│   ├── 07_LSTM_GRU_EO.ipynb
│   ├── LSTM_GWO.ipynb
│   └── LSTM_HHO.ipynb
│
├── output/
│   └── Experimental results, predictions, and evaluation reports
│
├── scripts/
│   └── Model execution, notebook generation, and verification scripts
│
├── src/
│   ├── dataset.py
│   ├── recurrent_models.py
│   ├── eo_optimizer.py
│   ├── gru_tuner.py
│   ├── metrics.py
│   └── visualizations.py
│
├── tests/
│   └── Model validation and verification scripts
│
├── .gitignore
├── run_all_models.py
└── README.md
```

*Note: This is a simplified representation of the main project folders and files. Some experimental datasets and generated artifacts are excluded from the repository.*

## ⚙️ Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/HarshiniGollapelly/Hydroelectric-Cyber-Attack-Detection.git
```

### 2. Navigate to the Project Directory

```bash
cd Hydroelectric-Cyber-Attack-Detection
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

Install the required Python packages used by the project. For example:

```bash
pip install tensorflow torch pandas numpy scikit-learn matplotlib shap fastapi uvicorn openpyxl
```

Additional dependencies may be required depending on the module or notebook being executed.

### 5. Start the Backend

If the FastAPI application instance is named `app` inside `backend/app.py`, run:

```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8080 --reload
```

### 6. Access the API Documentation

Open the following address in your browser:

```text
http://127.0.0.1:8080/docs
```

### 7. Open the Frontend Dashboard

Open the frontend through the configured frontend server or the method supported by the application.

**Important:** The dataset files are excluded from this repository because of their large size. Obtain the required dataset separately and place the files in the expected local data directories before running workflows that depend on them.

## 📈 Expected Outputs

The framework provides the following outputs:

- Classification of input activities as normal or malicious.
- Cyberattack prediction results and associated probabilities.
- Comparison of the four primary LSTM-based models.
- TOPSIS-based model ranking.
- SHAP-based feature importance and prediction explanations.
- Risk assessment based on detected activities.
- Relevant security recommendations.
- CSV-based prediction results and evaluation reports.
- Interactive dashboard visualizations.

## 🚀 Future Enhancements

- Integration with real-time power generation system monitoring.
- Evaluation using additional industrial control system datasets.
- Testing with datasets collected from actual hydroelectric environments.
- Improved threat intelligence and security recommendation capabilities.
- Further optimization of deep learning models.
- Deployment and evaluation in practical cyber-physical infrastructure environments.

## 👩‍💻 Author

**Harshini Gollapelly**

B.Tech – Computer Science and Engineering (Data Science)

Gokaraju Rangaraju Institute of Engineering and Technology, Hyderabad

**GitHub:** [HarshiniGollapelly](https://github.com/HarshiniGollapelly)

---

⭐ If you find this project useful, consider giving the repository a star.