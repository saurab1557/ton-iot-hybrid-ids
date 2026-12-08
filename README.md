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

## How to run in VS Code (recommended)

1. Install **Python 3.9+** (tick *Add Python to PATH* on Windows) and the VS Code **Python** extension.
2. In VS Code: *File → Open Folder…* and choose the `ton-iot-hybrid-ids` folder.
3. Open a terminal (*Terminal → New Terminal*) and run:
   ```bash
   python -m venv .venv
   # Windows:      .venv\Scripts\activate
   # macOS/Linux:  source .venv/bin/activate
   python -m pip install --upgrade pip setuptools wheel
   python -m pip install -r requirements.txt
   ```
4. *Ctrl+Shift+P → Python: Select Interpreter* → pick the one in `.venv`.
5. Put the dataset files in `data/` and `data/telemetry/` (see above).
6. Open `hybrid_ids.py` and click **Run Python File** (▶ top right), or run `python hybrid_ids.py`.

Results are printed in the terminal; all plots and tables are saved in the `results/` folder.
If your computer is slow, set `MAX_ROWS = 100000` at the top of `hybrid_ids.py` for a quicker run.

The notebook `hybrid_ids.ipynb` contains the same code; to use it in VS Code also install the
**Jupyter** extension and choose the `.venv` kernel (top right of the notebook).

## Requirements

Python 3.9+ and the packages in `requirements.txt`.
