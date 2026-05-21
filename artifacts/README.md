# Artifacts Folder

Place your trained model files here before running the app locally or deploying it.

Expected files:

- `best_model.pt`
- `train_manifest.csv`
- `class_names.json` (recommended)

Important:

- Do **not** commit large model checkpoints directly to GitHub unless you are using Git LFS.
- The app repository can stay clean by keeping these files local and documenting how to obtain them from Kaggle outputs.
