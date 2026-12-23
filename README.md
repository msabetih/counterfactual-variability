# Counterfactual Variability

GitHub repository: [msabetih/counterfactual-variability](https://github.com/msabetih/counterfactual-variability)

This project looks at counterfactual explanations for loan approval models. A counterfactual explains what small changes could change a model's prediction from rejected to approved.

The project trains several machine learning models and keeps the models with the best performance. It then finds applicants who were rejected by all of the selected models and generates possible counterfactuals for them.

The features that can change are:

- Annual income
- Loan amount
- Loan term
- CIBIL score

The program changes a maximum of two features at a time. It compares the counterfactuals produced by different models and by three normalization methods: range, standard deviation, and median absolute deviation (MAD).

## How to run the project

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the main experiment:

```bash
python main.py
```

This trains the models and saves the generated counterfactuals in the `results` folder.

Next, run the analysis:

```bash
python analyze.py
```

This compares the counterfactual explanations and saves the summary files in the `results` folder.

The data exploration notebook can also be opened with Jupyter:

```bash
jupyter notebook notebooks/loan_approval_exploration.ipynb
```

## File structure

```text
counterfactual-variability/
├── data/
│   └── loan_approval_dataset.csv
├── notebooks/
│   └── loan_approval_exploration.ipynb
├── results/
│   ├── counterfactuals.csv
│   ├── coverage.csv
│   ├── model_performance.csv
│   └── variability_summary.csv
├── analyze.py
├── counterfactuals.py
├── data.py
├── main.py
├── models.py
├── requirements.txt
└── README.md
```

- `data.py` loads, cleans, and splits the dataset.
- `models.py` trains and evaluates the machine learning models.
- `counterfactuals.py` generates and selects the counterfactual explanations.
- `main.py` runs the main experiment.
- `analyze.py` compares the results from different models and normalization methods.
- `notebooks/loan_approval_exploration.ipynb` contains basic data exploration and visualizations.

## Results

The main results are saved as CSV files:

- `model_performance.csv` shows the performance of each model and which models were selected.
- `counterfactuals.csv` contains the counterfactual found for each applicant, model, and normalization method.
- `coverage.csv` shows how often each method found a counterfactual.
- `variability_summary.csv` shows how often the models or normalization methods produced different explanations.

These counterfactuals explain the predictions made by the trained models. They do not guarantee that a real bank would approve the suggested changes.
