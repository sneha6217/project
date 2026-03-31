from flask import Flask, render_template, request, redirect, url_for
app = Flask(__name__, static_folder='static')
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import warnings

warnings.filterwarnings('ignore')
def create_sample_data(n_samples=1000):
    """Create sample fraud detection data"""
    np.random.seed(42)
    data = {
        'transaction_amount': np.random.uniform(10, 10000, n_samples),
        'transaction_frequency': np.random.randint(1, 50, n_samples),
        'unusual_location': np.random.randint(0, 2, n_samples),
        'time_of_day': np.random.randint(0, 24, n_samples),
        'device_change': np.random.randint(0, 2, n_samples),
        'failed_attempts': np.random.randint(0, 5, n_samples),
        'is_fraud': np.random.randint(0, 2, n_samples)
    }
    return pd.DataFrame(data)

class FraudDetectionSystem:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        
    def train(self, X_train, y_train):
        """Train the fraud detection model"""
        X_train_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_train_scaled, y_train)
        print("Model trained successfully!")
        
    def predict(self, X_test):
        """Predict fraud cases"""
        X_test_scaled = self.scaler.transform(X_test)
        return self.model.predict(X_test_scaled)
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        predictions = self.predict(X_test)
        print("\nClassification Report:")
        print(classification_report(y_test, predictions))
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, predictions))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')
if __name__ == "__main__":
    df = create_sample_data()
    X = df.drop('is_fraud', axis=1)
    y = df['is_fraud']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create and train system
    fraud_system = FraudDetectionSystem()
    fraud_system.train(X_train, y_train)
    
    # Evaluate
    fraud_system.evaluate(X_test, y_test)
    
    print("\nFraud Detection System Ready!")
    app.run(debug=True)