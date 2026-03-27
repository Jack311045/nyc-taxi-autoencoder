"""
Minimal Streamlit app for the NYC Taxi Autoencoder.

This app provides a simple web interface to:
1. Load a CSV or Parquet dataset
2. Select numeric features
3. Configure training hyperparameters
4. Train an autoencoder with a 2D bottleneck
5. Visualize the learned 2D latent space
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Import our custom modules
from model import Autoencoder, AutoencoderTrainer
from data import TaxiDataLoader


# ============= PAGE CONFIGURATION =============
st.set_page_config(
    page_title="NYC Taxi Autoencoder",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("NYC Taxi Autoencoder Demo")
st.markdown("""
Learn a 2D bottleneck autoencoder to visualize taxi trip data in latent space.
""")


# ============= SIDEBAR: DATA LOADING =============
st.sidebar.header("Data Loading")

# Create example data path
data_dir = Path("data")
data_dir.mkdir(exist_ok=True)

# Check if a sample file exists
sample_files = list(data_dir.glob("*.csv")) + list(data_dir.glob("*.parquet"))

if sample_files:
    st.sidebar.write(f"Found {len(sample_files)} local file(s)")
    use_local = st.sidebar.radio(
        "Data source:",
        ["Use local file", "Upload CSV/Parquet"],
        index=0,
    )
else:
    use_local = False
    st.sidebar.info("No local data files found. Please upload a CSV or Parquet file.")

if use_local and sample_files:
    selected_file = st.sidebar.selectbox(
        "Choose a file:",
        sample_files,
    )
    data_path = selected_file
else:
    uploaded_file = st.sidebar.file_uploader(
        "Upload CSV or Parquet file:",
        type=["csv", "parquet"],
    )
    if uploaded_file is not None:
        # Save uploaded file to temp location
        temp_path = data_dir / uploaded_file.name
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        data_path = temp_path
        st.sidebar.success(f"Uploaded: {uploaded_file.name}")
    else:
        data_path = None

# Add max rows slider
max_rows = st.sidebar.slider(
    "Max rows to load:",
    min_value=1000,
    max_value=50000,
    value=10000,
    step=1000,
    help="Limit rows for faster processing during development",
)

if data_path is None:
    st.warning("Please upload or select a data file to begin.")
    st.stop()


# ============= LOAD AND CACHE DATA =============
@st.cache_data
def load_data(file_path, max_rows):
    """Load data with caching for performance."""
    loader = TaxiDataLoader(file_path)
    loader.load(nrows=max_rows)
    return loader.df


df = load_data(str(data_path), max_rows)

st.sidebar.success(f"Loaded {len(df)} rows, {len(df.columns)} columns")


# ============= SIDEBAR: FEATURE SELECTION =============
st.sidebar.header("Feature Selection")

# Get numeric columns
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

st.sidebar.write(f"Found {len(numeric_cols)} numeric columns:")

# Feature selection checkboxes
selected_features = st.sidebar.multiselect(
    "Select features for training:",
    numeric_cols,
    default=numeric_cols[:min(10, len(numeric_cols))],  # Default first 10
)

if not selected_features:
    st.sidebar.error("Please select at least one feature.")
    st.stop()

st.sidebar.success(f"Selected {len(selected_features)} features")


# ============= SIDEBAR: HYPERPARAMETERS =============
st.sidebar.header("Training Parameters")

# Activation function
activation_name = st.sidebar.selectbox(
    "Nonlinearity:",
    ["ReLU", "LeakyReLU", "GELU", "Tanh"],
    index=0,
)

# Map activation names to torch modules
activation_map = {
    "ReLU": nn.ReLU(),
    "LeakyReLU": nn.LeakyReLU(0.2),
    "GELU": nn.GELU(),
    "Tanh": nn.Tanh(),
}
activation = activation_map[activation_name]

# Optimizer (fixed to Adam for simplicity)
st.sidebar.write("Optimizer: Adam")

# Learning rate
learning_rate = st.sidebar.slider(
    "Learning rate:",
    min_value=0.00001,
    max_value=0.1,
    value=0.001,
    step=0.00001,
    format="%.5f",
)

# Batch size
batch_size = st.sidebar.slider(
    "Batch size:",
    min_value=16,
    max_value=512,
    value=64,
    step=16,
)

# Number of epochs
num_epochs = st.sidebar.slider(
    "Number of epochs:",
    min_value=10,
    max_value=500,
    value=100,
    step=10,
)

# Validation split
val_split = st.sidebar.slider(
    "Validation split (%):",
    min_value=5,
    max_value=50,
    value=20,
    step=5,
)

# Weight decay
weight_decay = st.sidebar.slider(
    "Weight decay (L2 regularization):",
    min_value=0.0,
    max_value=0.1,
    value=0.0,
    step=0.001,
)


# ============= PREPROCESS DATA =============
st.sidebar.header("Data Preprocessing")

if st.sidebar.button("Preprocess Data", key="preprocess_btn"):
    with st.spinner("Preprocessing..."):
        loader = TaxiDataLoader(str(data_path))
        loader.load(nrows=max_rows)  # IMPORTANT: respect max_rows slider
        features = loader.preprocess(selected_features, fit_scaler=True)
        
        # Store in session state
        st.session_state["features"] = features
        st.session_state["loader"] = loader
        st.session_state["feature_names"] = selected_features
        
        st.success(f"Preprocessed: {features.shape}")

if "features" not in st.session_state:
    st.info("Click 'Preprocess Data' in sidebar to begin training.")
    st.stop()

features = st.session_state["features"]
loader = st.session_state["loader"]
feature_names = st.session_state["feature_names"]


# ============= MAIN LAYOUT: TRAIN & VISUALIZE =============
col1, col2 = st.columns([1, 2])

with col1:
    st.header("Training")
    
    if st.button("Train Autoencoder", key="train_btn"):
        with st.spinner("Training... this may take a moment"):
            # Prepare data
            n_samples = features.shape[0]
            n_val = int(n_samples * val_split / 100)
            n_train = n_samples - n_val
            
            # Random split
            indices = np.random.permutation(n_samples)
            train_idx = indices[:n_train]
            val_idx = indices[n_train:]
            
            X_train = features[train_idx]
            X_val = features[val_idx]
            
            # Create PyTorch datasets and dataloaders
            train_dataset = TensorDataset(torch.from_numpy(X_train).float())
            val_dataset = TensorDataset(torch.from_numpy(X_val).float())
            
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
            
            # Initialize model
            input_dim = features.shape[1]
            model = Autoencoder(
                input_dim=input_dim,
                hidden_dims=[128, 64, 16],
                bottleneck_dim=2,
                activation=activation,
            )
            
            # Initialize trainer
            trainer = AutoencoderTrainer(
                model=model,
                device=torch.device("cpu"),
                learning_rate=learning_rate,
                weight_decay=weight_decay,
            )
            
            # Training loop
            train_losses = []
            val_losses = []
            
            progress_placeholder = st.empty()
            loss_chart_placeholder = st.empty()
            
            for epoch in range(num_epochs):
                # Train for one epoch
                train_loss = trainer.train_epoch(train_loader)
                train_losses.append(train_loss)
                
                # Validate
                val_loss = trainer.evaluate(val_loader)
                val_losses.append(val_loss)
                
                # Update progress
                if (epoch + 1) % 10 == 0 or epoch == 0:
                    progress_text = f"Epoch {epoch + 1}/{num_epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}"
                    progress_placeholder.info(progress_text)
                    
                    # Update loss chart
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        y=train_losses,
                        mode='lines',
                        name='Train Loss',
                        line=dict(color='blue'),
                    ))
                    fig.add_trace(go.Scatter(
                        y=val_losses,
                        mode='lines',
                        name='Val Loss',
                        line=dict(color='red'),
                    ))
                    fig.update_layout(
                        title="Training Progress",
                        xaxis_title="Epoch",
                        yaxis_title="Loss",
                        height=300,
                        hovermode='x unified',
                    )
                    loss_chart_placeholder.plotly_chart(fig, use_container_width=True)
            
            # Get latent representations (only from training data, not validation)
            latents = trainer.get_latent(train_loader).numpy()
            
            st.write(f"Data shapes - Features: {features.shape}, Train latent: {latents.shape}")
            
            # Store results in session state
            st.session_state["model"] = model
            st.session_state["latents"] = latents
            st.session_state["train_losses"] = train_losses
            st.session_state["val_losses"] = val_losses
            
            st.success("Training complete!")

with col2:
    st.header("Latent Space Visualization")
    
    if "latents" in st.session_state:
        latents = st.session_state["latents"]
        
        # Create scatter plot
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=latents[:, 0],
            y=latents[:, 1],
            mode='markers',
            marker=dict(
                size=5,
                color=np.arange(len(latents)),
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Sample Index"),
            ),
            text=[f"Sample {i}" for i in range(len(latents))],
            hovertemplate="<b>%{text}</b><br>Z1: %{x:.2f}<br>Z2: %{y:.2f}<extra></extra>",
        ))
        
        fig.update_layout(
            title="2D Latent Embeddings",
            xaxis_title="Latent Dimension 1",
            yaxis_title="Latent Dimension 2",
            height=600,
            hovermode='closest',
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Summary statistics
        st.subheader("Latent Space Statistics")
        col_z1, col_z2 = st.columns(2)
        
        with col_z1:
            st.metric("Z1 Mean", f"{latents[:, 0].mean():.3f}")
            st.metric("Z1 Std", f"{latents[:, 0].std():.3f}")
        
        with col_z2:
            st.metric("Z2 Mean", f"{latents[:, 1].mean():.3f}")
            st.metric("Z2 Std", f"{latents[:, 1].std():.3f}")
    else:
        st.info("Click 'Train Autoencoder' on the left to generate latent embeddings.")


# ============= FOOTER =============
st.markdown("---")
st.markdown("""
About this demo:
This app trains a simple fully-connected autoencoder with a 2D bottleneck to learn a 
nonlinear dimensionality reduction of NYC taxi trip data. The learned 2D latent space 
preserves structure that can be visualized for insights into trip patterns.
""")
