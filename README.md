# 🚀 Esports Match Predictor & Strategy Tool

*A data-driven web application that leverages machine learning to predict League of Legends match outcomes and reveal the underlying strategic composition of teams.*

![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25%2B-red.svg)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3%2B-orange.svg)

---

## 🎯 Project Overview

In the world of competitive esports, data is king. However, most analysis stops at simple win/loss predictions. This project goes a step further by answering not only **"Who will win?"** but also **"How will they win?"**.

By integrating a predictive classifier with an unsupervised clustering model, this tool provides a unique strategic overview. It identifies hidden player archetypes within a team, offering a deeper understanding of a team's composition and potential win conditions. This entire pipeline is wrapped in a clean, interactive Streamlit application.

!
---

## ✨ Key Features

* **Interactive Team Selection**: Choose from a dropdown of pre-defined professional teams or manually select 5 players to create a custom "dream team".
* **Probabilistic Prediction**: Get a clear, percentage-based win probability for each team, powered by a Random Forest model.
* **Strategic Archetype Analysis**: Instantly see the strategic roles of the predicted winning team, revealing their composition of "Hyper-Carries," "Enablers," and other discovered archetypes.
* **Clean & Responsive UI**: A simple two-step interface built with Streamlit for a seamless user experience.

---

## 📊 Results & Key Insights

* **High-Accuracy Prediction**: The predictive model achieved a robust **F1-Score of approximately 0.89**, indicating a strong ability to predict match outcomes from player data.
* **Discovery of Player Archetypes**: K-Means clustering successfully identified four distinct and strategically meaningful player roles from the data:
    * **The Frontliner**: The team's durable initiator who absorbs damage.
    * **The Enabler**: A low-economy, high-utility player focused on map control.
    * **The Finisher**: A highly efficient, safe damage dealer with an exceptionally high KDA.
    * **The Hyper-Carry**: The team's primary damage engine, receiving the most resources.

---

## ⚙️ How It Works: The Methodology

1.  **Data Processing & Feature Engineering**: Raw match data from Oracle's Elixir was cleaned and filtered. Advanced features like **KDA Ratio** and **Role Performance Deltas** were engineered to provide context beyond raw stats.

2.  **Supervised Learning (Prediction)**: A **Random Forest Classifier** was trained on thousands of player performances to learn the patterns that lead to a win.

3.  **Unsupervised Learning (Strategy)**: A **K-Means Clustering** algorithm was used to segment players based on their gameplay style. The optimal number of clusters (k=4) was determined using the **Elbow Method** and **Silhouette Score analysis**.

4.  **Synthesis & Deployment**: Both trained models were integrated into a **Streamlit** application that allows users to select teams, receive a real-time prediction, and get a strategic breakdown.

---

## 📂 Project Structure
```
ProphEsports/
├── .gitignore          # Tells Git which files to ignore
├── app.py              # The main Streamlit application script
├── final_player_data.csv # The cleaned data used by the app
├── kmeans_model.joblib   # The saved K-Means clustering model
├── prediction_model.joblib # The saved Random Forest model
├── scaler.joblib       # The saved StandardScaler object
├── requirements.txt    # Required libraries for the project
└── README.md           # You are here!
```
---

## 💻 Technologies Used

* **Core Libraries**: Python, Pandas, Scikit-learn
* **Web App**: Streamlit
* **Data Visualization**: Matplotlib
* **Model Persistence**: Joblib

---

## 🏃 How to Run Locally

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/Kalpesh1Sharma/ProphEsports](https://github.com/Kalpesh1Sharma/ProphEsports)
    cd ProphEsports
    ```
2.  **Create and activate a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```
3.  **Install the required libraries:**
    ```bash
    pip install -r requirements.txt
    ```
4.  **Run the Streamlit app:**
    ```bash
    streamlit run app.py
    ```

---

## 📈 Future Improvements

* **Live Data Integration**: Connect the app to a live API to fetch up-to-date player stats for real-time predictions.
* **Advanced Modeling**: Experiment with other models like XGBoost or LightGBM to potentially increase predictive accuracy.
* **Deeper Analysis**: Incorporate champion-specific data (e.g., win rates, counters) into the feature set. 
