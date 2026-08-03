import os
import csv
from datetime import datetime, timedelta
import numpy as np

def generate_dummy_data():
    base_dir = "allData"
    underliers = ["NIFTY"]
    dates = ["20221101", "20221102"]
    expiry = "221103"
    
    os.makedirs(base_dir, exist_ok=True)
    np.random.seed(42)
    
    for d in dates:
        day_dir = os.path.join(base_dir, f"NSE_{d}")
        fut_dir = os.path.join(day_dir, "Futures (Continuous)")
        opt_dir = os.path.join(day_dir, "Options")
        os.makedirs(fut_dir, exist_ok=True)
        os.makedirs(opt_dir, exist_ok=True)
        
        start_time = datetime.strptime(f"{d} 09:15:00", "%Y%m%d %H:%M:%S")
        end_time = datetime.strptime(f"{d} 15:30:00", "%Y%m%d %H:%M:%S")
        n_seconds = int((end_time - start_time).total_seconds()) + 1
        
        for underlier in underliers:
            start_price = 18000.0
            steps = np.random.normal(0, 1.0, n_seconds)
            steps += 0.05 if d == "20221101" else -0.05
            prices = start_price + np.cumsum(steps)
            
            fut_path = os.path.join(fut_dir, f"{underlier}-I.csv")
            with open(fut_path, "w", newline="") as f:
                writer = csv.writer(f)
                for i in range(0, n_seconds, 5):
                    t = start_time + timedelta(seconds=i)
                    writer.writerow([t.strftime("%Y%m%d"), t.strftime("%H:%M:%S"), round(prices[i], 2), 100, 1000])
            
            strikes = list(range(17900, 18200, 50))
            for strike in strikes:
                for opt_type in ["CE", "PE"]:
                    opt_path = os.path.join(opt_dir, f"{underlier}{expiry}{strike}{opt_type}.csv")
                    with open(opt_path, "w", newline="") as f:
                        writer = csv.writer(f)
                        for i in range(0, n_seconds, 5):
                            t = start_time + timedelta(seconds=i)
                            fut_px = prices[i]
                            time_to_expiry_days = max(
                                (datetime.strptime("20221103 15:30:00", "%Y%m%d %H:%M:%S") - t).total_seconds() / (24*3600),
                                0.001
                            )
                            intrinsic = max(0, fut_px - strike) if opt_type == "CE" else max(0, strike - fut_px)
                            time_val = 50 * np.sqrt(time_to_expiry_days) * np.exp(-((fut_px - strike)**2) / 10000)
                            opt_px = max(0.05, intrinsic + time_val + np.random.normal(0, 0.5))
                            writer.writerow([t.strftime("%Y%m%d"), t.strftime("%H:%M:%S"), round(opt_px, 2), 50, 500])

if __name__ == "__main__":
    generate_dummy_data()
    print("Dummy data generated successfully in 'allData' folder.")
