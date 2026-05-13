"""
app.py — Streamlit UI for the restaurant recommender.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from recommender import Recommender, load_ratings, load_restaurants


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Restaurant Recommender",
    page_icon="🍽️",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Cached data + model loading
# ---------------------------------------------------------------------------

@st.cache_data
def _load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_ratings(), load_restaurants()


@st.cache_resource
def _build_recommender() -> Recommender:
    ratings, restaurants = _load_data()
    return Recommender(ratings=ratings, restaurants=restaurants)


rec = _build_recommender()
picker = rec.restaurants_for_picker()


# ---------------------------------------------------------------------------
# Sidebar — controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🍽️ Your taste")
    st.caption(
        "Pick the restaurants you've enjoyed. We'll find others with "
        "similar rating patterns from other diners."
    )

    # Build a display label "Name — cuisines" -> placeID map so the
    # multiselect shows something more useful than a numeric ID.
    label_to_id: dict[str, int] = {}
    for _, row in picker.iterrows():
        cuisines = row["cuisines"] if row["cuisines"] != "unknown" else "—"
        label = f"{row['name']}  ({cuisines})"
        label_to_id[label] = int(row["placeID"])

    chosen_labels = st.multiselect(
        "Restaurants you've liked",
        options=list(label_to_id.keys()),
        help="Choose 2–5 for the strongest recommendations.",
    )
    liked_ids = [label_to_id[lbl] for lbl in chosen_labels]

    st.divider()

    top_n = st.slider("How many recommendations?", 5, 20, 10)

    # Optional filters.
    all_cuisines = sorted({
        c.strip()
        for cs in picker["cuisines"].dropna()
        for c in cs.split(";")
        if c.strip() and c.strip() != "unknown"
    })
    cuisine_filter = st.selectbox("Cuisine filter", ["Any"] + all_cuisines)
    price_filter = st.selectbox("Price tier", ["Any", "low", "medium", "high"])

    st.divider()
    with st.expander("About"):
        st.markdown(
            "**Engine:** Item-item collaborative filtering with cosine "
            "similarity over a user × restaurant rating matrix.\n\n"
            "**Data:** UCI Restaurant & Consumer dataset — 130 "
            "restaurants, 138 users, 1,161 ratings on a 0/1/2 scale.\n\n"
            "Ratings are shifted to {−1, 0, +1} before similarity is "
            "computed, so disliked restaurants actively push candidates "
            "away instead of being silently absent."
        )


# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------

st.title("Restaurant Recommendations")
st.caption(
    "An interactive recommender built on pandas, cosine similarity, "
    "and Streamlit."
)

tab_recs, tab_insights, tab_data = st.tabs(
    ["🎯 Recommendations", "📊 Insights", "🗂️ Dataset"]
)


# -------- Recommendations tab ----------------------------------------------
with tab_recs:
    if not liked_ids:
        st.info(
            "👈 Pick at least one restaurant you've enjoyed from the "
            "sidebar to get personalised recommendations. With no "
            "selections, we'll show what's popular overall."
        )

    recs = rec.recommend(
        liked_ids,
        top_n=top_n,
        cuisine_filter=cuisine_filter,
        price_filter=price_filter,
    )

    if recs.empty:
        st.warning(
            "No recommendations matched your filters. Try widening "
            "the cuisine or price filter, or picking different "
            "restaurants."
        )
    else:
        # Headline recommendation card.
        top = recs.iloc[0]
        st.subheader("Top pick")
        c1, c2 = st.columns([2, 1])
        with c1:
            st.markdown(f"### {top['name']}")
            st.write(
                f"**Cuisine:** {top['cuisines']}  \n"
                f"**Price:** {top['price']}  \n"
                f"**Ambience:** {top.get('ambience', '—')}  \n"
                f"**Location:** {top.get('city', '—')}, {top.get('state', '—')}"
            )
            if "why" in top.index:
                st.success(top["why"])
        with c2:
            st.metric(
                "Similarity score",
                f"{top['score']:.2f}",
                help="Sum of cosine similarities to the restaurants you liked.",
            )
            if pd.notna(top.get("avg_rating")):
                st.metric(
                    "Avg rating from diners",
                    f"{top['avg_rating']:.2f} / 2",
                    help=f"Based on {int(top['num_ratings'])} ratings.",
                )

        st.divider()
        st.subheader("Full list")

        display = recs.copy()
        display = display.rename(columns={
            "name": "Restaurant",
            "cuisines": "Cuisine",
            "price": "Price",
            "ambience": "Ambience",
            "city": "City",
            "score": "Score",
            "avg_rating": "Avg rating",
            "num_ratings": "# ratings",
            "why": "Why",
        })
        columns_to_show = [
            "Restaurant", "Cuisine", "Price", "Ambience",
            "City", "Score", "Avg rating", "# ratings", "Why",
        ]
        columns_to_show = [c for c in columns_to_show if c in display.columns]

        st.dataframe(
            display[columns_to_show],
            hide_index=True,
            use_container_width=True,
            column_config={
                "Score": st.column_config.ProgressColumn(
                    "Score",
                    help="Sum of cosine similarity to your liked restaurants.",
                    format="%.2f",
                    min_value=0.0,
                    max_value=float(display["Score"].max()) if not display.empty else 1.0,
                ),
                "Avg rating": st.column_config.NumberColumn(format="%.2f"),
            },
        )


# -------- Insights tab -----------------------------------------------------
with tab_insights:
    if recs.empty:
        st.info("Adjust the sidebar to generate recommendations, then come back here for insights.")
    else:
        st.subheader("Where your recommendations are")

        map_df = recs[["latitude", "longitude", "name"]].dropna().copy()
        if not map_df.empty:
            # Tag liked restaurants too, so you can see your picks and the recs together.
            liked_geo = rec.restaurants[rec.restaurants["placeID"].isin(liked_ids)][
                ["latitude", "longitude", "name"]
            ].copy()
            liked_geo["kind"] = "liked"
            map_df["kind"] = "recommended"
            combined = pd.concat([liked_geo, map_df], ignore_index=True)
            # st.map can't color by category without a column trick, so
            # we use a simple display here.
            st.map(combined[["latitude", "longitude"]], zoom=10)
            st.caption(
                f"Showing {len(map_df)} recommended restaurants"
                + (f" alongside your {len(liked_geo)} liked picks." if not liked_geo.empty else ".")
            )
        else:
            st.write("No geographic info available for the recommendations.")

        st.divider()
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Cuisines among your recs")
            breakdown = rec.cuisine_breakdown(recs["placeID"].tolist())
            if breakdown.empty:
                st.write("No cuisine information available.")
            else:
                st.bar_chart(breakdown.set_index("cuisine"))

        with col2:
            st.subheader("Price tier among your recs")
            price_counts = recs["price"].value_counts()
            if not price_counts.empty:
                st.bar_chart(price_counts)
            else:
                st.write("No price information available.")

        st.divider()
        st.subheader("How the recommendations decompose")
        st.caption(
            "Each recommendation is most similar to one of the restaurants "
            "you picked. Here's how the picks contributed:"
        )
        if "why" in recs.columns:
            contribution = recs["why"].value_counts().rename_axis("Driven by").reset_index(name="# recs")
            st.dataframe(contribution, hide_index=True, use_container_width=True)


# -------- Dataset tab ------------------------------------------------------
with tab_data:
    stats = rec.dataset_stats()
    st.subheader("Dataset at a glance")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Users", stats["n_users"])
    m2.metric("Restaurants", stats["n_restaurants"])
    m3.metric("Ratings", stats["n_ratings"])
    m4.metric("Density", f"{stats['density_pct']:.2f}%")

    m5, m6 = st.columns(2)
    m5.metric("Avg ratings / user", f"{stats['avg_ratings_per_user']:.1f}")
    m6.metric("Avg ratings / restaurant", f"{stats['avg_ratings_per_restaurant']:.1f}")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Rating distribution")
        rating_dist = rec.ratings["rating"].value_counts().sort_index()
        rating_dist.index = ["0 — disliked", "1 — okay", "2 — liked"]
        st.bar_chart(rating_dist)

    with col2:
        st.subheader("Top cuisines in the catalogue")
        all_rows = []
        for cs in rec.restaurants["cuisines"].dropna():
            for c in cs.split(";"):
                c = c.strip()
                if c and c != "unknown":
                    all_rows.append(c)
        cuisine_counts = pd.Series(all_rows).value_counts().head(10)
        st.bar_chart(cuisine_counts)

    st.divider()
    st.subheader("All restaurants")
    st.dataframe(
        rec.restaurants[[
            "placeID", "name", "cuisines", "city", "state",
            "price", "Rambience", "alcohol", "dress_code",
        ]].rename(columns={"Rambience": "ambience"}),
        hide_index=True,
        use_container_width=True,
    )
