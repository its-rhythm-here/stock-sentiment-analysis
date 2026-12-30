# Stock sentiment and one-day returns

Can a model distinguish positive one-day returns from flat or negative returns using tweets and market data? [Open the notebook](mth443_code.ipynb) to compare a random forest with a decision tree on the same 20 features.

**Status** · Completed MTH443 team project at IIT Kanpur. The analysis is exploratory.

## What the models picked up

The random forest ranked the volume-to-price ratio, trading volume and last price highest. Both models include sentiment and market data, so this comparison leaves the contribution of sentiment alone unresolved.

![Random forest feature importance, led by the volume-to-price ratio, trading volume and last price.](docs/feature-importance.png)

After cleaning, the notebook sorts **367,620 rows** by date, trains on the first 80% and evaluates the remaining 73,524. Each row represents a tweet linked to a stock. The positive class means `1_DAY_RETURN > 0`.

| Model | Accuracy | Positive F1 |
| --- | ---: | ---: |
| Random forest | 65.41% | 0.62 |
| Decision tree | 65.05% | 0.62 |
| Always predict flat or negative | 60.96% | 0.00 |

The saved confusion matrices show the trade-off. The decision tree identified **573 more positive rows** than the forest and made **841 more false positive predictions**. The last row is a reference calculated from the test class counts.

> [!IMPORTANT]
> The sentiment thresholds use the full sample. The split also places 25 stock–date pairs from 26 September 2018 on both sides. These scores may overstate performance on future dates. A forecasting evaluation would need separate dates and thresholds fitted only on training data.

## How it works

1. Repair shifted CSV columns, align types and encode monthly and weekly cycles.
2. Score tweets in batches of 128 with [FinBERT](https://huggingface.co/ProsusAI/finbert). Derive the positive-minus-negative probability and a three-way sentiment label.
3. Combine those signals with the supplied LSTM and TextBlob polarities, prices, volatility, volume and calendar features.
4. Fit both classifiers, compare their errors and explore groups of dates with K-means.

## Run the notebook

Use Python 3.11 with a CUDA-capable NVIDIA GPU. The inference cell explicitly selects `cuda`. Install [PyTorch for your CUDA environment](https://pytorch.org/get-started/locally/) first, then install the remaining imports and launch JupyterLab.

```bash
python -m pip install "pandas<3" numpy matplotlib seaborn scikit-learn xgboost transformers tqdm jupyterlab
python -m jupyter lab mth443_code.ipynb
```

1. Obtain the [stock returns and tweet sentiment dataset](https://www.kaggle.com/datasets/thedevastator/tweet-sentiment-s-impact-on-stock-returns). Place `full_dataset-release.csv` beside the notebook with its original column names.
2. Run the cells in order. The first FinBERT run downloads model weights. The CSV and weights are excluded from this repository.
3. Compare the classification reports, confusion matrices and feature rankings. Clear any displayed tweet text and account handles before sharing a rerun.

<details>
<summary>Reading the sentiment plots</summary>

The final `FINBERT_CLASS` column uses the alphabetical ordering from `LabelEncoder`. Negative is 0, neutral is 1 and positive is 2. The daily return density plot reverses the positive and negative legend labels. Its saved output is omitted here. The original plotting code is preserved.

</details>

## Repository layout

| File | Contents |
| --- | --- |
| [mth443_code.ipynb](mth443_code.ipynb) | Data cleaning, FinBERT inference, model comparison and clustering |
| `docs/feature-importance.png` | Random forest chart from the saved notebook |
