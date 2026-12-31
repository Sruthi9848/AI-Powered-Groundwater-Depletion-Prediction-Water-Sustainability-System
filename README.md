# 💧 AI-Powered Groundwater Depletion Prediction & Water Sustainability System

An AI-powered web application that predicts groundwater levels across locations in India. It helps users understand groundwater depletion through historical trends, future predictions, risk indicators, and water conservation tips.

## 🎯 Problem Statement

Groundwater depletion is a major concern for farmers and communities. Existing groundwater readings are often difficult to understand. This project converts historical groundwater data into simple predictions and visual insights to support better water-resource awareness.

## 🚀 Key Features

- Predicts groundwater levels for the next reading, six months, and one year.
- Displays historical groundwater trends and prediction ranges.
- Classifies groundwater depletion risks into four levels.
- Provides an interactive groundwater map of India.
- Offers water conservation recommendations.
- Includes AquaGuard chatbot for groundwater-related queries.
- Compares machine learning models and their performance.

## 🖥️ Application Pages

| Page | Description |
|---|---|
| 🏠 Home | Application introduction |
| 💧 Check My Water | Groundwater predictions and risk analysis |
| 🗺️ India Map | Location-wise groundwater risk visualization |
| 🌱 Save Water | Water conservation tips |
| 💬 Ask AquaGuard | Groundwater information chatbot |
| 📊 Data and Models | Dataset and model performance |

## 📊 Dataset

**Source:** Central Ground Water Board (CGWB)

| Detail | Value |
|---|---:|
| Period | 2000–2022 |
| Wells | 2,759 |
| Districts | 365 |
| States and Territories | 19 |
| Total Readings | 219,258 |
| Missing Data | 13.6% |

The dataset contains location details, well information, geographical coordinates, and seasonal groundwater measurements.

## ⚙️ Methodology

1. **Data Preprocessing:** Cleaned and organized historical groundwater readings.
2. **Feature Engineering:** Extracted seasonal trends, previous readings, and historical averages.
3. **Model Development:** Evaluated five approaches:
   - Linear Regression
   - Random Forest
   - Gradient Boosting
   - Last Reading Baseline
   - Same Season Last Year Baseline
4. **Model Evaluation:** Used chronological training, validation, and testing splits to prevent future data leakage.
5. **Prediction:** Selected Random Forest as the best-performing model.

## 📈 Model Performance

Test results for next-reading predictions (2020–2022):

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | **1.13 m** | **1.78 m** | **0.835** |
| Gradient Boosting | 1.13 m | 1.79 m | 0.833 |
| Linear Regression | 1.17 m | 1.86 m | 0.820 |
| Same Season Last Year | 1.50 m | 2.51 m | 0.672 |
| Last Reading | 1.73 m | 2.69 m | 0.623 |

**Best Model:** Random Forest, with an MAE of 1.13 m.

## 🔍 Key Findings

- Average groundwater depth was highest in May (8.02 m).
- Average groundwater depth was lowest in August (4.48 m).
- Punjab recorded approximately 9% rapidly declining wells among eligible states.
- Historical seasonal average was the most influential prediction feature.
- Prediction interval achieved 84% test coverage against an 80% target.

## 🚦 Risk Classification

| Risk | Annual Groundwater Decline |
|---|---|
| 🟢 Low | Stable or rising |
| 🟡 Moderate | 0.1–0.5 m |
| 🟠 High | 0.5–1 m |
| 🔴 Critical | Above 1 m |

*These are project-defined thresholds, not official CGWB categories.*

## 🛠️ Technology Stack

- **Python** – Programming language
- **Streamlit** – Web application
- **Pandas & NumPy** – Data processing
- **Scikit-learn** – Machine learning
- **Altair** – Data visualization

## ▶️ Installation and Execution

**1. Install dependencies**

```bash
pip install streamlit pandas numpy scikit-learn altair
```

**2. Place the dataset** in the same folder as `india_water_app.py`:

`CGWB_India_filtered_GWLs_ref_sy_2000_2022.csv`

**3. Run the application**

```bash
python -m streamlit run india_water_app.py
```

**4. Open:** `http://localhost:8501`

## ⚠️ Limitations

- Dataset contains readings only up to 2022.
- Rainfall and groundwater extraction are not considered.
- Predictions are limited to locations available in the dataset.
- Predictions should not be used alone for borewell drilling decisions.

## 🔮 Future Enhancements

- Integrate updated groundwater and rainfall data.
- Add Telugu, Hindi, and other language support.
- Improve predictions using additional environmental features.
- Introduce alerts for high-risk locations.

## 📚 Dataset Reference

K. Satish Kumar and team (2025). *Quality controlled, reliable groundwater level data with corresponding specific yield over India.*

[Dataset DOI](https://doi.org/10.6084/m9.figshare.29293877.v3)

## 👩‍💻 Developed By

**Sruthi Aluvala**
