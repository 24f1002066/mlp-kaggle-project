# Workstation rental price tiers (Kaggle)

Predicting which of four price tiers a rental workspace belongs to. This was the Kaggle competition for the Machine Learning Practice course at IIT Madras.

**Rank 134 | best macro F1 0.72252 | 56 submissions**

Notebook: [`24f1002066-notebook-2026t3.ipynb`](24f1002066-notebook-2026t3.ipynb)

## Data

- 279,746 training listings and 114,538 test listings
- About 60 columns: location, size, booking terms, reviews, facilities and operator details
- Four fairly balanced tiers (22% to 29% each)

The data belongs to the competition, so it is not in this repo.

## What I did

1. **Cleaning.** Capped impossible booking terms (some were millions of days). Kept missing review scores as a signal, because they are missing only when a listing has no reviews.
2. **Features.** Went from about 60 columns to 292: distance from the city centre, one column per facility, seats per workstation, and how each listing compares with others in its zone or building.
3. **Validation.** Split by operator, so no operator appears in both training and validation. A random split would let the model recognise operators instead of learning prices.
4. **Models.** Compared five models with a dummy baseline, tuned LightGBM and CatBoost, then combined them.

## Model comparison

Trained on a sample of 30,000 listings, scored on 10,000 from operators the model had never seen.

| Model | Train macro F1 | Validation macro F1 |
|---|---|---|
| CatBoost | 0.749 | **0.674** |
| LightGBM | 0.972 | 0.671 |
| Random Forest | 0.995 | 0.657 |
| Logistic Regression | 0.681 | 0.654 |
| KNN | 0.636 | 0.566 |
| Dummy baseline | 0.252 | 0.251 |

## What I learned

- **A high training score means little.** Random Forest scored 0.995 in training and 0.657 on new operators. Plain Logistic Regression was almost as good, at 0.654.
- **KNN struggled** with hundreds of features.
- **Size matters most, but not alone.** Seats, zones and workstations had the strongest link with the price tier.

## Run it

Open the notebook on Kaggle with the competition data attached. The paths start with `/kaggle/input/`.

Python, pandas, scikit-learn, LightGBM, CatBoost
