import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Streamlit App Title
st.title("Energy Efficiency in Smart Buildings")

# Upload Dataset
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    
    st.write("### Data Preview")
    st.write(df.head())

    # Data Preprocessing
    df.dropna(inplace=True)
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)
    df['hour'] = df.index.hour
    df['day_of_week'] = df.index.dayofweek

    # Feature Selection
    features = ['T1', 'RH_1', 'T2', 'RH_2', 'T3', 'RH_3', 'T4', 'RH_4', 'T5', 'RH_5',
                'T6', 'RH_6', 'T7', 'RH_7', 'T8', 'RH_8', 'T9', 'RH_9', 'T_out', 'Press_mm_hg',
                'RH_out', 'Windspeed', 'Visibility', 'Tdewpoint', 'hour', 'day_of_week']
    features = [col for col in features if col in df.columns]
    X = df[features]
    y = df['Appliances']

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train the Model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    # Model Evaluation
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    st.write("### Model Evaluation")
    st.write(f"Mean Absolute Error: {mae}")
    st.write(f"Mean Squared Error: {mse}")
    st.write(f"R-squared Score: {r2}")

    # Graph 1: Actual vs Predicted Energy Consumption
    st.write("### Actual vs Predicted Energy Consumption")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(y_test.values[:100], label="Actual Energy Consumption")
    ax.plot(y_pred[:100], label="Predicted Energy Consumption", linestyle="dashed")
    ax.legend()
    ax.set_title("Actual vs. Predicted Energy Consumption")
    ax.set_xlabel("Time")
    ax.set_ylabel("Energy Consumption (Wh)")
    st.pyplot(fig)

    # Graph 2: Feature Importance
    st.write("### Feature Importance")
    feature_importances = pd.Series(model.feature_importances_, index=features)
    fig, ax = plt.subplots()
    feature_importances.nlargest(10).plot(kind='barh', ax=ax)
    ax.set_title("Top 10 Important Features")
    st.pyplot(fig)

    # Graph 3: Error Distribution
    st.write("### Error Distribution")
    errors = y_test - y_pred
    fig, ax = plt.subplots()
    sns.histplot(errors, bins=30, kde=True, ax=ax)
    ax.set_title("Prediction Errors Distribution")
    st.pyplot(fig)

    # Interactive Prediction Form
    st.write("### Predict Energy Consumption")
    input_data = {}
    for feature in features:
        input_data[feature] = st.number_input(f"{feature}", value=float(df[feature].mean()))
    input_df = pd.DataFrame([input_data])
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)
    st.write(f"Predicted Energy Consumption: {prediction[0]} Wh")