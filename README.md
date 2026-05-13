# 🍽️ Restaurant Recommender

An interactive restaurant recommendation system built with **pandas**,
**cosine similarity**, and **Streamlit**. Pick the restaurants you've
enjoyed and the app surfaces others with similar rating patterns,
along with cuisine, price, and geographic insights.

## How it works

1. **Data cleaning (`recommender.py` → `load_restaurants`, `load_ratings`)**
   The UCI Restaurant & Consumer dataset is split across nine CSVs.
   We load them with pandas, normalise inconsistent text categories
   (`Wine_Beer`, `Wine-Beer`, `wine beer`), aggregate the many-to-one
   tables (cuisines, parking, payments) onto each restaurant, and patch
   a Latin-1 encoding quirk in two of the source files.

2. **Rating matrix**
   We pivot `rating_final.csv` into a 138 × 130 user × restaurant
   matrix. Ratings are shifted from `{0, 1, 2}` to `{−1, 0, +1}` before
   similarity is computed, so a disliked restaurant actively pushes
   candidates away rather than being indistinguishable from "not rated".

3. **Item-item cosine similarity**
   `sklearn.metrics.pairwise.cosine_similarity` on the transposed
   matrix gives a 130 × 130 restaurant similarity matrix.

4. **Scoring**
   When you pick a set of restaurants `L`, every other restaurant `c`
   is scored as `score(c) = Σ_l∈L similarity(c, l)`. We also record,
   for each `c`, the single best-matching `l` so the UI can explain
   "*Similar to: Gorditas Doña Gloria*".

5. **Streamlit UI (`app.py`)**
   - **Sidebar** — multiselect picker, top-N slider, cuisine and
     price filters.
   - **Recommendations tab** — top pick card, full sortable list with
     a similarity-score progress bar, and "why this was recommended".
   - **Insights tab** — map of your picks + recs, cuisine and price
     breakdowns of the recs, and a contribution table showing which
     picks drove which recs.
   - **Dataset tab** — overall stats, rating distribution, top
     cuisines, and the full restaurant catalogue.

## Project structure

```
restaurant_recommender/
├── app.py              # Streamlit UI
├── recommender.py      # Data loading + recommendation engine
├── requirements.txt
├── README.md
└── data/               # UCI Restaurant & Consumer CSVs
    ├── rating_final.csv
    ├── geoplaces2.csv
    ├── chefmozcuisine.csv
    ├── chefmozparking.csv
    ├── chefmozaccepts.csv
    ├── chefmozhours4.csv
    ├── userprofile.csv
    ├── usercuisine.csv
    └── userpayment.csv
```

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app will open at `http://localhost:8501`.

## Why item-item (and not user-user)?

A first-time visitor has no rating history, so user-user CF needs a
cold-start workaround. With item-item we treat the user's "liked"
picks as a query and score all other items by aggregate similarity —
which works the moment they tick the first box. This is the same
intuition behind Amazon's "customers who liked X also liked…".

## Dataset

Restaurant & Consumer Data, UCI Machine Learning Repository —
Blanca Vargas-Govea, Juan Gabriel González-Serna, Rafael Ponce-Medellín.
*Effects of relevant contextual features in the performance of a
restaurant recommender system*, RecSys'11 CARS workshop.
