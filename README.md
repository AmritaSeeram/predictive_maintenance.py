# Predictive Maintenance

A Python script demonstrating predictive maintenance using machine learning. It simulates sensor data (temperature, vibration, pressure) and trains a Random Forest classifier to predict equipment failures.

## Features

- Generates synthetic sensor data
- Trains a machine learning model to predict failures
- Provides feature importance analysis to explain predictions
- Visualizes the importance of different sensors in failure prediction

## Requirements

- Python 3.x
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Installation

Install the required dependencies using pip:

```bash
pip install numpy pandas matplotlib scikit-learn
```

## Usage

Run the script:

```bash
python predictive_maintenance.py
```

The script will:
1. Generate fake sensor data
2. Train a Random Forest model
3. Make a prediction on a new sample
4. Display feature importance explaining the prediction
5. Show a bar chart of feature importance

## Output

- Sample data preview
- Model accuracy score
- Prediction result (1 = Failure, 0 = Safe)
- Feature importance ranking
- Bar chart visualization

## License

This project is for educational purposes.
