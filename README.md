# NYC Taxi Autoencoder Demo

A simple web app to demonstrate nonlinear dimensionality reduction using autoencoders on NYC taxi trip data.

## Features

- Load and preprocess taxi trip data
- Select numeric features for training
- Train a 2D bottleneck autoencoder
- Visualize the learned latent space
- Compare with different hyperparameters

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the app:
   ```bash
   streamlit run app.py
   ```

## Data

The app works with CSV or Parquet files containing NYC taxi data. A sample dataset is included in the `data/` folder.
