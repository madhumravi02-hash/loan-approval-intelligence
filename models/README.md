# Model artifacts

Run `python -m src.train` after preparing data to create `best_model.joblib` and `metadata.json`. Optionally install TensorFlow and run `python -m src.ann` to create the ANN artifacts. Generated model files are ignored by Git because they depend on the dataset used for training.

Record data provenance, training date, package versions, evaluation metrics, and model limitations when preparing a submission. Never treat a trained model file as validated for real lending.
