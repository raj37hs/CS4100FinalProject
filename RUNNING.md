# Running the project

For Phase 2, I added the Transformer implementation in `transformer.py` and the model comparison in `evaluate.py`. Both files are in the main project folder.

From that folder, run the added tests first:

```sh
python -m pytest tests/test_transformer.py tests/test_evaluation.py
```

The first test file checks the Transformer, and the second checks the evaluation code.

Then run:

```sh
python evaluate.py
```

This runs the experiments for both phases, including the Transformer.

The results are saved in the `results/` folder:

- `mini.csv`: Phase 1 results on the smaller dataset.
- `metrics.csv`: F1, AUC and confusion matrix counts for each model on the full dataset. Average the five repeats for each model to get the results in the report.
- `predictions.csv`: Actual labels, predicted scores, blend weights and decision thresholds for each test fold.

The report, including the model comparisons and reflection, is in `report/Report.pdf`.
