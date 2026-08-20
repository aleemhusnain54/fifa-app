# ⚽ FIFA Rating Predictor App

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit_learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)

A comprehensive Machine Learning Web Application built with **Streamlit** to predict a FIFA player's Overall Rating based on their performance attributes. This project was developed as part of a **Big Data Analysis Project**.

---

## 🌟 Features

- **Dark FIFA-Themed UI:** A stunning, premium dark mode interface with interactive components and custom CSS.
- **Exploratory Data Analysis (EDA):** Interactive visualizations including overall rating distribution, nationality breakdown, positional averages, feature correlation heatmaps, and more.
- **Machine Learning (Train Model):** Train a **Random Forest Regressor** directly from the web app. Tune hyperparameters like Test Split, Number of Trees, and Max Tree Depth. Real-time evaluation with R², MAE, RMSE metrics, and feature importance charts.
- **Interactive Player Predictor:** Use interactive sliders to configure a player's physical and technical stats (Pace, Shooting, Passing, Dribbling, Defending, Physic, etc.). Predict their overall rating and view their dynamic Radar Chart and categorized Tier (e.g., "World Class / ICON").
- **Flexible Data Sources:** Supports uploading a CSV/Excel file or using a built-in randomly generated sample dataset for demonstrations.

---

## 🔧 Technology Stack

- **Python:** Core programming language
- **Pandas / NumPy:** Data cleaning, preprocessing, and numerical operations
- **Scikit-Learn:** Machine learning (Random Forest Regression)
- **Matplotlib / Seaborn:** Data visualization and radar charts
- **Streamlit:** Web framework for the interactive front-end
- **OpenPyXL:** Excel file parsing

---

## 📥 Dataset

This application is designed to work with the **"FIFA 21 complete player dataset"** from Kaggle (by *stefanoleone992*).
- File to use: `players_21.csv` or compatible Excel variations.
- *Note: If no dataset is uploaded, the app will automatically generate dummy sample data to demonstrate functionality.*

---

## 🚀 Installation & Setup

1. **Clone the repository or navigate to the project directory:**
   ```bash
   cd fifa-app
   ```

2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   # source venv/bin/activate  # On macOS/Linux
   ```

3. **Install the required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit application:**
   ```bash
   streamlit run fifa_app.py
   ```

---

## 📖 How to Use

1. **Data Source Configuration (Sidebar):**
   - Choose between "Demo Data" (simulated dataset) or "Upload Kaggle CSV" to use real FIFA data.
2. **Navigate using Tabs:**
   - **📊 Overview:** View dataset statistics, missing values, and a data sample.
   - **📈 Visualizations:** Explore the distribution of player stats, correlation heatmaps, and relationships between potential and overall rating.
   - **🤖 Train Model:** Train the Random Forest Regressor by clicking `Train Model Now`. You can tweak the test split percentage, number of trees, and maximum depth. Check the MAE, R², and feature importance once trained.
   - **⭐ Predict:** (Requires training the model first!) Slide the gauges for Age, Pace, Shooting, etc., and hit `Predict Overall Rating` to see the results and radar chart.
   - **📋 About:** Context regarding the project and problem statement.

---

## 👨‍💻 Development Information

- **Goal:** Predict a player's real value/overall rating from granular performance attributes.
- **Target Audience:** Scouts, football clubs, and fans.

Enjoy predicting the next World Class FIFA star! ⚽
