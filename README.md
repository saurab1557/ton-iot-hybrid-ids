# Hybrid Cyber-Physical Intrusion Detection (TON_IoT)

This project detects attacks on IoT systems using machine learning on two kinds of data from the **TON_IoT** dataset:

- **Cyber layer**: network traffic records (`Train_Test_Network.csv`)
- **Physical layer**: IoT device telemetry (fridge, GPS, thermostat, etc.)

It then combines both into a single **hybrid fused detector** and explains the predictions with **SHAP** and **LIME**.

## What the notebook does

| Step | Description |
|------|-------------|
| 1–3 | Load the network dataset and plot the attack-type distribution |
| 4–5 | Pre-process and train Random Forest, XGBoost, KNN and Linear SVM |
| 6–7 | Confusion matrix and ROC curve for the best cyber model |
| 8–9 | Merge the telemetry files and train a physical-layer Random Forest |
| 10–11 | Build the hybrid fused detector and compare it with the single-domain models |
| 12–13 | Global (SHAP) and local (LIME) explanations |

## Project structure

```
.
├── hybrid_ids.ipynb      # main notebook
├── requirements.txt
├── data/                 # not included, see below
│   ├── Train_Test_Network.csv
│   └── telemetry/
│       └── *.csv         # Train_Test_IoT_*.csv files
└── README.md
```

## Getting the data

The dataset is not included in this repository because of its size. Download the TON_IoT **Train_Test** datasets from the UNSW Canberra website (https://research.unsw.edu.au/projects/toniot-datasets) and place them as shown above:

- `Train_Test_Network.csv` → `data/`
- the IoT telemetry `Train_Test_IoT_*.csv` files → `data/telemetry/`

## How to run

```bash
git clone https://github.com/saurab1557/ton-iot-hybrid-ids.git
cd ton-iot-hybrid-ids
pip install -r requirements.txt
jupyter notebook hybrid_ids.ipynb
```

Run the cells in order from top to bottom.

## Requirements

Python 3.9+ and the packages in `requirements.txt`.
