import os
import numpy as np
import tensorflow as tf
from pathlib import Path
from datetime import datetime
import logging

from engine.data.datasets_creation import create_datasets
from engine.modeling.ft_transformer import create_model, FeatureTokenizerTransformer
from engine.config import config as cfg

logger = logging.getLogger(__name__)

def test_model_workflow():
    """Test the full workflow of creating, saving, and loading the model."""
    
    # Step 1: Create datasets
    logger.info("Creating datasets...")
    pipeline_data = create_datasets(use_enriched_cache=True)
    
    # Get dimensions from the data
    n_targets = pipeline_data.pretraining['train'].y.shape[1]
    
    # Step 2: Create model
    logger.info("Creating model...")
    model = create_model(
        data=pipeline_data.pretraining['train'].X,
        output_dim=n_targets,
        cat_cardinalities=pipeline_data.cat_cardinalities
    )
    
    # Step 3: Test forward pass with a small batch
    logger.info("Testing forward pass...")
    X_batch = pipeline_data.pretraining['train'].get_prediction_data()
    y_pred = model(X_batch, training=False)
    logger.info(f"Forward pass output shape: {y_pred.shape}")
    
    # Step 4: Save model
    save_path = cfg.ARTIFACTS_DIR / "ft_transformer"
    logger.info(f"Saving model to {save_path}")
    model.save_with_hyperparameters(save_path)
    
    # Step 5: Load model
    logger.info("Loading model...")
    loaded_model = FeatureTokenizerTransformer.load_from_saved(save_path)
    
    # Step 6: Validate loaded model
    logger.info("Validating loaded model...")
    
    # Compare predictions
    y_pred_loaded = loaded_model(X_batch, training=False)
    
    # Check if predictions are identical
    np.testing.assert_allclose(
        y_pred.numpy(),
        y_pred_loaded.numpy(),
        rtol=1e-5,
        atol=1e-5,
        err_msg="Loaded model predictions don't match original model"
    )
    
    # Check if hyperparameters match
    assert model.hyperparameters == loaded_model.hyperparameters, \
        "Loaded model hyperparameters don't match original model"
    
    logger.info("✅ Model validation successful! Original and loaded models are identical.")
    
    return model, loaded_model, pipeline_data

def test_model_training():
    """Test the model's training loop."""
    logger.info("Starting model training test...")
    
    # Step 1: Create datasets
    pipeline_data = create_datasets(use_enriched_cache=True)
    n_targets = pipeline_data.pretraining['train'].y.shape[1]
    
    # Step 2: Create model
    model = create_model(
        data=pipeline_data.pretraining['train'].X,
        output_dim=n_targets,
        cat_cardinalities=pipeline_data.cat_cardinalities
    )
    
    # Step 3: Get a small batch of data for testing
    X_full = pipeline_data.pretraining['train'].get_prediction_data()
    y_full = pipeline_data.pretraining['train'].y
    
    # Use only a small subset for the test (first 64 samples)
    batch_size = 64
    X_batch = {
        'categorical': X_full['categorical'][:batch_size],
        'continuous': X_full['continuous'][:batch_size]
    }
    y_batch = y_full[:batch_size]
    
    # Log data shapes and statistics
    logger.info(f"X_batch shape: {X_batch['categorical'].shape}, {X_batch['continuous'].shape}")
    logger.info(f"y_batch shape: {y_batch.shape}")
    logger.info(f"y_batch mean: {np.mean(y_batch)}, std: {np.std(y_batch, axis=0)}")
    
    # Store initial weights (make sure model is built first)
    # Build the model by calling it once
    _ = model(X_batch, training=False)
    initial_weights = [w.numpy().copy() for w in model.trainable_variables]
    
    # Step 4: Compile the model with a larger learning rate
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)  # Increased from default 0.001
    model.compile(
        optimizer=optimizer,
        loss='mean_squared_error',
        metrics=['mae', 'mse']  # Added metrics for TensorBoard
    )
    
    # Set up TensorBoard callback with a descriptive run name
    current_time = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = cfg.LOGS_DIR / "tensorboard" / f"run_10epochs_{current_time}"
    tensorboard_callback = tf.keras.callbacks.TensorBoard(
        log_dir=log_dir,
        histogram_freq=1,  # Generate histograms every epoch
        update_freq='epoch',  # Update logs at the end of each epoch
        profile_batch='100,120'  # Profile batches 100 to 120 for performance analysis
    )
    
    # Step 5: Train the model for more epochs
    logger.info(f"Training model with TensorBoard logging to {log_dir}")
    history = model.fit(
        X_batch,
        y_batch,
        epochs=50,  # Increased from 5 to 10 epochs
        batch_size=32,
        verbose=1,
        callbacks=[tensorboard_callback],
        validation_split=0.2  # Added validation split for monitoring
    )
    
    # Step 6: Validate training
    logger.info("Validating training results...")
    
    # Log the loss history
    logger.info("Loss history:")
    for epoch, loss in enumerate(history.history['loss']):
        logger.info(f"Epoch {epoch + 1}: {loss:.6f}")
    
    # Check that loss has been recorded and is not NaN
    assert 'loss' in history.history
    assert not np.isnan(history.history['loss'][-1]), "Loss is NaN after training."
    
    # Check that loss decreased
    assert history.history['loss'][-1] < history.history['loss'][0], \
        "Loss did not decrease during training"
    
    # Check that weights have been updated
    final_weights = model.trainable_variables
    weights_are_updated = False
    weight_changes = []
    for i, (initial_w, final_w) in enumerate(zip(initial_weights, final_weights)):
        diff = np.max(np.abs(initial_w - final_w.numpy()))
        weight_changes.append(diff)
        if diff > 1e-6:  # More precise threshold
            weights_are_updated = True
            logger.info(f"Weight at index {i} changed by {diff}")
    
    if not weights_are_updated:
        logger.error("Maximum weight changes:")
        for i, change in enumerate(weight_changes[:10]):  # Show only first 10 to avoid truncation
            logger.error(f"Weight {i}: {change:.10f}")
        if len(weight_changes) > 10:
            logger.error(f"... and {len(weight_changes) - 10} more weights")
    
    assert weights_are_updated, "Model weights were not updated after training."
    
    logger.info("✅ Model training test successful!")
    logger.info(f"TensorBoard logs saved to {log_dir}")
    logger.info("To view training metrics, run: tensorboard --logdir={log_dir}")

def test_dropout_behavior():
    """Test that dropout behaves correctly in training and inference modes."""
    logger.info("Starting dropout behavior test...")

    # Step 1: Create datasets and model
    pipeline_data = create_datasets(use_enriched_cache=True)
    n_targets = pipeline_data.pretraining['train'].y.shape[1]
    model = create_model(
        data=pipeline_data.pretraining['train'].X,
        output_dim=n_targets,
        cat_cardinalities=pipeline_data.cat_cardinalities,
        dropout_rate=0.5  # Use a high dropout rate for a more reliable test
    )

    # Step 2: Get a batch of data
    X_batch = pipeline_data.pretraining['train'].get_prediction_data()

    # Step 3: Test inference mode (training=False)
    logger.info("Testing inference mode (dropout should be off)...")
    output1_inference = model(X_batch, training=False)
    output2_inference = model(X_batch, training=False)
    np.testing.assert_allclose(
        output1_inference.numpy(),
        output2_inference.numpy(),
        rtol=1e-6,
        atol=1e-6,
        err_msg="Outputs should be identical in inference mode"
    )

    # Step 4: Test training mode (training=True)
    logger.info("Testing training mode (dropout should be on)...")
    output1_training = model(X_batch, training=True)
    output2_training = model(X_batch, training=True)
    
    # Check if outputs are different
    are_different = not np.allclose(
        output1_training.numpy(),
        output2_training.numpy(),
        rtol=1e-6,
        atol=1e-6
    )
    assert are_different, "Outputs should be different in training mode due to dropout"

    logger.info("✅ Dropout behavior test successful!")

if __name__ == "__main__":
    # Create artifacts directory if it doesn't exist
    artifacts_dir = cfg.ARTIFACTS_DIR
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    
    # Run the tests
    test_model_workflow()
    test_model_training()
    test_dropout_behavior()
    
    # Print model summary
    logger.info("\nModel Architecture Summary:")
    # Create a small batch for model.build()
    model, _, pipeline_data = test_model_workflow()  # Now this will work
    dummy_cat = tf.zeros((1, len(pipeline_data.cat_cardinalities)), dtype=tf.int32)
    dummy_cont = tf.zeros((1, pipeline_data.pretraining['train'].X.continuous_dim), dtype=tf.float32)
    model({"categorical": dummy_cat, "continuous": dummy_cont}, training=False)
    model.summary() 