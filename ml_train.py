import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib


def extract_features_and_labels(fut_path):
    df = pd.read_csv(fut_path, header=None, names=["date", "time", "price", "vol", "oi"])
    df['datetime'] = pd.to_datetime(df['date'].astype(str) + ' ' + df['time'])
    df = df.set_index('datetime')

    df['returns'] = df['price'].pct_change()
    df['rolling_std_5m'] = df['returns'].rolling('5min').std()
    df['mom_1m'] = df['price'] / df['price'].shift(12) - 1
    df['mom_5m'] = df['price'] / df['price'].shift(60) - 1
    df['target_return'] = df['price'].shift(-60) / df['price'] - 1
    df['target'] = (df['target_return'] > 0).astype(int)

    df.dropna(inplace=True)
    return df


def main():
    base_dir = "allData"
    if not os.path.exists(base_dir):
        print(f"Error: {base_dir} not found. Run generate_dummy_data.py first.")
        return

    all_data = []
    for day_dir in sorted(os.listdir(base_dir)):
        if day_dir.startswith("NSE_"):
            fut_path = os.path.join(base_dir, day_dir, "Futures (Continuous)", "NIFTY-I.csv")
            if os.path.exists(fut_path):
                all_data.append(extract_features_and_labels(fut_path))

    if not all_data:
        print("No data found.")
        return

    dataset = pd.concat(all_data)
    features = ['returns', 'rolling_std_5m', 'mom_1m', 'mom_5m']
    X = dataset[features]
    y = dataset['target']

    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples.")

    model = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"Test Accuracy: {acc:.4f}")

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/directional_model.joblib")
    print("Model saved to models/directional_model.joblib")


if __name__ == "__main__":
    main()
