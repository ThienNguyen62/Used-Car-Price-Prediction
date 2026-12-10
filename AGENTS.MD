# AGENTS.md

## 1. Project Context

This project is an educational End-to-End Machine Learning project for used car price prediction.

The primary objective is to understand the complete Machine Learning lifecycle, not merely to produce a working application.

## 2. Documentation

Read the README.md and relevant documents in the docs/ directory before implementing any task.

The docs/ directory contains business requirements, technical decisions, data analysis, model evaluation, and implementation guidelines.

If documentation and implementation conflict, report the conflict before making changes.

## 3. Development Rules

- Implement only the requested phase or task.
- Do not implement future phases without explicit approval.
- Do not modify unrelated files.
- Keep the architecture simple and maintainable.
- Explain important technical decisions.
- Do not introduce unnecessary dependencies.
- Do not fabricate data, metrics, or test results.
- Report errors, limitations, and unverified assumptions.

## 4. Machine Learning Rules

- Preserve the original dataset in data/raw/.
- Do not overwrite raw data.
- Prevent data leakage.
- Fit learned preprocessing transformations on training data only.
- Establish a baseline before evaluating candidate models.
- Do not use the final test set for model selection or tuning.
- Use reproducible random seeds where appropriate.
- Save the preprocessing pipeline together with the trained model.
- Keep training and inference logically separated.

## 5. Testing Rules

- Verify the implemented functionality.
- Report commands executed and actual results.
- Do not claim successful testing if tests have not been executed.

## 6. Documentation Rules

- Keep documentation consistent with implementation.
- Write project documentation in Vietnamese.
- Use English for code identifiers and filenames.
- Clearly distinguish planned work from completed work.
- Update relevant documentation when requested.

## Notebook Rules

- Use Jupyter Notebooks for data exploration and model experiments.
- Use Python scripts for reusable preprocessing, training, evaluation, and inference.
- Ensure notebooks can run from top to bottom after restarting the kernel.
- Avoid hidden dependencies between notebooks.
- Keep notebook results consistent with project documentation.
- Select the project's `.venv` as the notebook kernel and verify that `ipykernel` is installed before running all cells.
- Use `notebooks/01_data_understanding.ipynb` as the entry point for Data Understanding.
