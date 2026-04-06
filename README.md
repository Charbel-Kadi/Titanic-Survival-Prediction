# Titanic Survival Prediction 🚢

## Overview
In this project, we took the Titanic dataset, cleaned and analyzed it to find new patterns and insights, then divided the data into test and training sets and fed them to three models to see which one would perform best. Logistic Regression achieved the best accuracy at 82%.

## Dataset
- **Source**: Kaggle — Titanic: Machine Learning from Disaster
- **Size**: 891 passengers, 12 features
- **Target**: Survived (0 = did not survive, 1 = survived)

## Features
| Feature | Description |
|---------|-------------|
| Pclass | Passenger class (1st, 2nd, 3rd) |
| Sex | Gender of the passenger |
| Age | Age in years |
| SibSp | Number of siblings/spouses aboard |
| Parch | Number of parents/children aboard |
| Fare | Ticket price in USD |
| Embarked | Port of embarkation (C, Q, S) |
| Cabin | Cabin number |

---

## Project Pipeline

### 1. Feature Engineering
- Extracted **Deck** from Cabin column (first letter represents the ship deck)
- Created **Family_size** by combining SibSp + Parch + 1
- Dropped redundant columns: PassengerId, Name, Ticket, Cabin, SibSp, Parch

### 2. Data Cleaning
- **Age** → 177 missing values (19.8%) imputed using group-based median by Pclass and Sex — smarter than overall median since 1st class passengers averaged 35-40 years vs 3rd class at 21-25
- **Embarked** → 2 missing values filled with most frequent port (S = Southampton)
- **Deck** → missing cabins filled with 'Unknown' category (most 3rd class passengers had no assigned cabin)

### 3. Key Insights

**Sex was the strongest predictor**
Females had a 75% survival rate vs only 19% for males — confirming the historical "women and children first" evacuation rule. This was the most impactful feature across all models.

**Passenger class directly determined survival**
1st class passengers had a 63% survival rate vs 25% for 3rd class. Lower class passengers were housed in lower decks, farther from lifeboats and given lower evacuation priority.

**Pclass and Deck were highly correlated (0.75)**
The deck letter directly reflected passenger class — upper decks (A, B, C) belonged to 1st class passengers, confirming that cabin location and social class were inseparable on the Titanic.

**Children had the highest survival rate**
Passengers aged 0-5 showed proportionally higher survival than any other age group, confirming the "children first" evacuation principle.

**Family size had a sweet spot**
Passengers traveling alone had only a 30% survival rate. Small families of 2-4 had the best survival rate (55-72%), while large families of 5+ had lower rates due to difficulty coordinating evacuation.

### 4. Model Comparison
Three models were trained and compared:

| Model | Accuracy |
|-------|----------|
| Logistic Regression | **82.1%** 🥇 |
| Random Forest Classifier | 81.6% 🥈 |
| XGBoost | 80.4% 🥉 |

Despite testing more complex models, Logistic Regression outperformed both — demonstrating that model complexity should match data size. With only 891 rows, simpler models generalize better.

### 5. Feature Importance (Logistic Regression Coefficients)
1. **Sex** — strongest predictor by far
2. **Pclass** — clear survival gradient across classes
3. **Family_size** — sweet spot at 2-4 members
4. **Embarked** — port of embarkation reflects passenger background

---

## Future Improvements
- Hyperparameter tuning to squeeze more accuracy from the models
- Submit predictions to the Kaggle leaderboard to benchmark against other data scientists
- Explore additional feature engineering (e.g. extracting titles from passenger names like Mr, Mrs, Master)

---

## Tools Used
- Python
- Pandas
- Seaborn & Matplotlib
- Scikit-learn
- XGBoost
- Google Colab
