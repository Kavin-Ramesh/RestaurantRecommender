"""
recommender.py — Data loading and similarity-based recommendation engine.

Pipeline:
    1. Load and clean the UCI Restaurant & Consumer CSVs.
    2. Build a user × restaurant rating matrix with pandas.
    3. Compute item-item cosine similarity between restaurants.
    4. Given a set of restaurants the user likes, score every other
       restaurant by summing similarity to the liked set and return
       the top-N.

The item-item approach is used (rather than user-user) so a brand-new
visitor with no rating history can get recommendations the moment they
tick a few restaurants they've enjoyed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


DATA_DIR = Path(__file__).parent / "data"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _read_csv(name: str) -> pd.DataFrame:
    """Read a CSV from the data folder, tolerating the Latin-1 encoding
    used by a couple of the source files (restaurant names contain
    Spanish characters)."""
    path = DATA_DIR / name
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def _clean_text(series: pd.Series) -> pd.Series:
    """Strip whitespace and lowercase a categorical-text column. The raw
    data contains 'Wine-Beer' vs 'Wine_Beer' and trailing spaces in a
    few cells; this normalises both."""
    return (
        series.astype(str)
        .str.strip()
        .str.replace("_", " ", regex=False)
        .str.replace("-", " ", regex=False)
        .str.lower()
    )


def load_restaurants() -> pd.DataFrame:
    """Return a single per-restaurant dataframe with name, location,
    price, ambience, accessibility, alcohol policy, dress code, plus a
    semicolon-joined string of cuisines and a count of accepted payment
    methods."""
    geo = _read_csv("geoplaces2.csv")
    cuisine = _read_csv("chefmozcuisine.csv")
    parking = _read_csv("chefmozparking.csv")
    payments = _read_csv("chefmozaccepts.csv")

    # Normalise categorical text once, here, so downstream code never
    # has to think about it again.
    for col in ("alcohol", "smoking_area", "dress_code", "price",
                "Rambience", "accessibility", "other_services"):
        if col in geo.columns:
            geo[col] = _clean_text(geo[col])

    # Aggregate the many-to-one tables.
    cuisine["Rcuisine"] = _clean_text(cuisine["Rcuisine"])
    cuisines_per_place = (
        cuisine.groupby("placeID")["Rcuisine"]
        .apply(lambda s: "; ".join(sorted(set(s))))
        .rename("cuisines")
    )

    parking["parking_lot"] = _clean_text(parking["parking_lot"])
    parking_per_place = (
        parking.groupby("placeID")["parking_lot"]
        .apply(lambda s: "; ".join(sorted(set(s))))
        .rename("parking")
    )

    payments_per_place = (
        payments.groupby("placeID")["Rpayment"]
        .nunique()
        .rename("payment_methods")
    )

    restaurants = (
        geo.merge(cuisines_per_place, on="placeID", how="left")
           .merge(parking_per_place, on="placeID", how="left")
           .merge(payments_per_place, on="placeID", how="left")
    )

    # Friendly fallbacks for empties.
    restaurants["cuisines"] = restaurants["cuisines"].fillna("unknown")
    restaurants["parking"] = restaurants["parking"].fillna("unknown")
    restaurants["payment_methods"] = restaurants["payment_methods"].fillna(0).astype(int)

    # Fix the one stubborn mojibake in the city column without dragging
    # in chardet — only one row is affected ("El Rincón…").
    if "name" in restaurants.columns:
        restaurants["name"] = restaurants["name"].astype(str).str.replace("\ufffd", "ó", regex=False)

    return restaurants


def load_ratings() -> pd.DataFrame:
    return _read_csv("rating_final.csv")


# ---------------------------------------------------------------------------
# Recommender
# ---------------------------------------------------------------------------

@dataclass
class Recommender:
    """Item-item cosine similarity recommender.

    Build it once, query it many times. The similarity matrix is a
    place_count × place_count float matrix indexed by placeID.
    """
    ratings: pd.DataFrame
    restaurants: pd.DataFrame

    def __post_init__(self) -> None:
        # We use the overall rating (0/1/2). food_rating and service_rating
        # are interesting auxiliary signals but the project brief is about
        # "preferences based on past ratings" -> use the main rating.
        # To make 0 ("dislike") informative for cosine, shift to {-1, 0, +1}
        # so a disliked restaurant pulls away from similar items rather
        # than just being absent.
        r = self.ratings.copy()
        r["signed_rating"] = r["rating"] - 1

        self.user_item: pd.DataFrame = r.pivot_table(
            index="userID",
            columns="placeID",
            values="signed_rating",
            fill_value=0,
        )

        # Item-item cosine: similarity between two restaurants is high
        # when many users gave them the same signed rating.
        sim = cosine_similarity(self.user_item.T.values)
        np.fill_diagonal(sim, 0.0)  # a restaurant should not recommend itself
        self.similarity: pd.DataFrame = pd.DataFrame(
            sim,
            index=self.user_item.columns,
            columns=self.user_item.columns,
        )

        # Popularity prior — used to break ties and as a fallback when
        # the user picks restaurants with very few overlapping raters.
        self.popularity: pd.Series = (
            r.groupby("placeID")["rating"].mean().rename("mean_rating")
        )
        self.rating_counts: pd.Series = (
            r.groupby("placeID").size().rename("n_ratings")
        )

    # ------------------------------------------------------------------
    # Lookups for the UI
    # ------------------------------------------------------------------

    @property
    def known_place_ids(self) -> list[int]:
        """Restaurants that have at least one rating — only these can
        appear in recommendations or in the 'pick what you like'
        selector. Restaurants without any ratings can't be reasoned
        about by cosine similarity."""
        return list(self.user_item.columns)

    def restaurants_for_picker(self) -> pd.DataFrame:
        """Restaurants we can offer in the 'pick what you like' UI:
        joined with names + cuisines, sorted alphabetically."""
        df = self.restaurants[self.restaurants["placeID"].isin(self.known_place_ids)].copy()
        df = df.merge(self.popularity, on="placeID", how="left")
        df = df.merge(self.rating_counts, on="placeID", how="left")
        return df.sort_values("name").reset_index(drop=True)

    # ------------------------------------------------------------------
    # Core recommendation
    # ------------------------------------------------------------------

    def recommend(
        self,
        liked_place_ids: list[int],
        top_n: int = 10,
        cuisine_filter: str | None = None,
        price_filter: str | None = None,
    ) -> pd.DataFrame:
        """Return the top-N recommended restaurants.

        Score for each candidate restaurant c =
            sum over l in liked_place_ids of similarity[c, l]

        Then optionally filter by cuisine substring or price tier, and
        return the top-N with their metadata attached.
        """
        liked = [p for p in liked_place_ids if p in self.similarity.columns]
        if not liked:
            # Fallback: highest-rated restaurants overall with enough
            # support to be trustworthy. We only build the `score`
            # column here; popularity + counts are joined uniformly
            # below for both branches.
            well_supported = self.popularity[self.rating_counts >= 5]
            scored = pd.DataFrame({
                "score": well_supported.values,
                "why": "Popular overall (no preferences provided)",
            }, index=well_supported.index)
            scored.index.name = "placeID"
        else:
            sim_to_liked = self.similarity[liked]
            scores = sim_to_liked.sum(axis=1)
            scores = scores.drop(labels=liked, errors="ignore")

            # Best contributing liked restaurant for each candidate —
            # used to explain "why" in the UI.
            best_match_idx = sim_to_liked.drop(index=liked, errors="ignore").values.argmax(axis=1)
            best_match_place = np.array(liked)[best_match_idx]

            scored = pd.DataFrame({
                "placeID": scores.index,
                "score": scores.values,
                "best_match_placeID": best_match_place,
            }).set_index("placeID")
            scored = scored[scored["score"] > 0]

        # Join metadata.
        meta = self.restaurants.set_index("placeID")[
            ["name", "cuisines", "price", "Rambience", "city", "state",
             "alcohol", "dress_code", "latitude", "longitude"]
        ]
        scored = scored.join(meta, how="left")
        scored = scored.join(self.popularity).join(self.rating_counts)

        # Optional filters.
        if cuisine_filter and cuisine_filter != "Any":
            scored = scored[scored["cuisines"].str.contains(
                cuisine_filter.lower(), na=False, regex=False
            )]
        if price_filter and price_filter != "Any":
            scored = scored[scored["price"] == price_filter.lower()]

        # Add "why this" column.
        if liked and "best_match_placeID" in scored.columns:
            name_lookup = self.restaurants.set_index("placeID")["name"].to_dict()
            scored["why"] = scored["best_match_placeID"].map(
                lambda pid: f"Similar to: {name_lookup.get(pid, 'a restaurant you liked')}"
            )

        scored = scored.sort_values("score", ascending=False).head(top_n)
        scored = scored.reset_index().rename(columns={
            "Rambience": "ambience",
            "n_ratings": "num_ratings",
            "mean_rating": "avg_rating",
        })
        return scored

    # ------------------------------------------------------------------
    # Insight helpers
    # ------------------------------------------------------------------

    def cuisine_breakdown(self, place_ids: list[int]) -> pd.DataFrame:
        """How many of the given restaurants serve each cuisine. Used
        for the 'insights' panel after recommending."""
        df = self.restaurants[self.restaurants["placeID"].isin(place_ids)]
        rows: list[tuple[str, int]] = []
        for cs in df["cuisines"].dropna():
            for c in cs.split(";"):
                c = c.strip()
                if c and c != "unknown":
                    rows.append((c, 1))
        if not rows:
            return pd.DataFrame(columns=["cuisine", "count"])
        return (
            pd.DataFrame(rows, columns=["cuisine", "count"])
            .groupby("cuisine", as_index=False).sum()
            .sort_values("count", ascending=False)
        )

    def dataset_stats(self) -> dict:
        return {
            "n_users": self.user_item.shape[0],
            "n_restaurants": self.user_item.shape[1],
            "n_ratings": int(self.ratings.shape[0]),
            "density_pct": 100 * self.ratings.shape[0] / (self.user_item.shape[0] * self.user_item.shape[1]),
            "avg_ratings_per_user": self.ratings.groupby("userID").size().mean(),
            "avg_ratings_per_restaurant": self.ratings.groupby("placeID").size().mean(),
        }
