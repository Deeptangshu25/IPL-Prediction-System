🏏 IPL Match Prediction System

A Machine Learning-based web application that predicts IPL match outcomes using historical match data and ball-by-ball analytics (2008–2026).

---

 🚀 Features

- 🔮 Predict match winner probability
- 📊 Uses 15+ years of IPL data
- ⚡ Real-time prediction via Flask API
- 🎯 Team strength based on batting & bowling
- 📈 Feature engineering (ELO, recent form, head-to-head)
- 🌐 Interactive frontend using Next.js
- 🎨 Animated UI with team logos & probability bars

---

 🧠 Tech Stack

 🔹 Machine Learning
- Python
- Pandas, NumPy
- Scikit-learn
- XGBoost

 🔹 Backend
- Flask (REST API)
- Joblib (model persistence)

 🔹 Frontend
- Next.js (React + TypeScript)
- Tailwind CSS

---

 📊 Dataset

- IPL Matches Dataset (2008–2026)
- Ball-by-ball Deliveries Dataset
- Custom engineered features:
  - Batting strength
  - Bowling strength
  - Head-to-head stats
  - Toss impact
  - Venue influence

---

 ⚙️ Project Structure

ipl-prediction-system/
│
├── backend/  Flask API
│ ├── app.py
│ ├── test_model.py
│
├── frontend/  Next.js app
│ ├── app/
│ ├── public/logos/
│
├── src/  ML pipeline
│ ├── train.py
│ ├── feature_engineering.py
│ ├── data_loader.py
│
├── data/  Datasets
├── models/  Saved model & scaler
├── README.md

---

 ▶️ How to Run

 1️⃣ Train Model

bash
python -m src.train
________________________________________
2️⃣ Run Backend
cd backend
python app.py
API runs on:
http://127.0.0.1:5000
________________________________________
3️⃣ Run Frontend
cd frontend
npm install
npm run dev
________________________________________
📡 API Example
POST /predict
{
  "team1": "Mumbai Indians",
  "team2": "Chennai Super Kings",
  "venue": "Wankhede Stadium"
}
Response:
{
  "team1_win_probability": 62.5,
  "team2_win_probability": 37.5
}
________________________________________
⚠️ Limitations
•	Predictions are probabilistic, not guaranteed
•	Model depends on historical patterns
•	Real-time factors (injuries, pitch, weather) not included
________________________________________
🚀 Future Improvements
•	Live data integration (Cricbuzz API)
•	Deep Learning models (LSTM for match sequence)
•	Player-level impact analysis
•	Advanced feature engineering (powerplay, death overs)
•	Deployment (AWS / Vercel)
________________________________________
👨‍💻 Author
Deeptangshu Sen
________________________________________
⭐ If you like this project
Give it a ⭐ on GitHub and share it!



