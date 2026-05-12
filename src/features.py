import numpy as np
import pandas as pd


def build_session_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per (user_id, user_session) to produce session-level features.

    Columns returned:
        user_id, user_session,
        num_views, num_carts, num_removes, num_purchases,
        session_duration_mins, distinct_products, distinct_categories,
        avg_price_viewed, max_price, cart_ratio,
        day_of_week, hour_of_day,
        session_purchased   ← classification target (1/0)
    """
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["event_time"]):
        df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    df["is_view"]     = (df["event_type"] == "view").astype("int8")
    df["is_cart"]     = (df["event_type"] == "cart").astype("int8")
    df["is_remove"]   = (df["event_type"] == "remove_from_cart").astype("int8")
    df["is_purchase"] = (df["event_type"] == "purchase").astype("int8")
    df["price_view"]  = df["price"].where(df["event_type"] == "view")

    grp = df.groupby(["user_id", "user_session"])

    agg = grp.agg(
        num_views           =("is_view",     "sum"),
        num_carts           =("is_cart",     "sum"),
        num_removes         =("is_remove",   "sum"),
        num_purchases       =("is_purchase", "sum"),
        distinct_products   =("product_id",  "nunique"),
        distinct_categories =("category_id", "nunique"),
        avg_price_viewed    =("price_view",  "mean"),
        max_price           =("price",       "max"),
        session_start       =("event_time",  "min"),
        session_end         =("event_time",  "max"),
    ).reset_index()

    agg["session_duration_mins"] = (
        (agg["session_end"] - agg["session_start"]).dt.total_seconds() / 60
    ).round(2)

    agg["cart_ratio"] = np.where(
        agg["num_views"] > 0,
        agg["num_carts"] / agg["num_views"],
        0.0,
    )

    agg["day_of_week"]       = agg["session_start"].dt.dayofweek
    agg["hour_of_day"]       = agg["session_start"].dt.hour
    agg["session_purchased"] = (agg["num_purchases"] > 0).astype(int)

    return agg.drop(columns=["session_start", "session_end"]).reset_index(drop=True)


def build_rfm_features(df: pd.DataFrame, reference_date=None) -> pd.DataFrame:
    """Compute per-user RFM and behavioral features.

    RFM core (recency, frequency, monetary) is derived from purchase events only.
    Additional features (avg_session_events, cart_ratio, category_diversity) use
    all event types.  Only users with at least one purchase are included.

    Args:
        df: Events DataFrame (must contain event_time, event_type, user_id,
            user_session, price, category_id).
        reference_date: Timestamp used to compute recency.  Defaults to
            max(event_time) of the passed DataFrame.  Pass "2019-11-01" for
            the standard Oct RFM convention.
    """
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["event_time"]):
        df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    # Align reference_date timezone with the DataFrame
    if reference_date is None:
        reference_date = df["event_time"].max()
    else:
        reference_date = pd.Timestamp(reference_date)
        tz = getattr(df["event_time"].dtype, "tz", None)
        if tz is not None and reference_date.tzinfo is None:
            reference_date = reference_date.tz_localize(tz)
        elif tz is not None:
            reference_date = reference_date.tz_convert(tz)

    purchases = df[df["event_type"] == "purchase"]

    rfm = (
        purchases.groupby("user_id")
        .agg(
            last_purchase=("event_time", "max"),
            frequency    =("event_time", "count"),
            monetary     =("price",      "sum"),
        )
        .reset_index()
    )
    rfm["recency_days"] = (reference_date - rfm["last_purchase"]).dt.days
    rfm = rfm.drop(columns=["last_purchase"])

    # avg_session_events across all events
    avg_sess = (
        df.groupby(["user_id", "user_session"])
        .size()
        .reset_index(name="session_events")
        .groupby("user_id")["session_events"]
        .mean()
        .reset_index()
        .rename(columns={"session_events": "avg_session_events"})
    )

    # cart_ratio at user level: total carts / total views
    ev_counts = (
        df.groupby(["user_id", "event_type"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    ev_counts.columns.name = None
    for col in ("view", "cart"):
        if col not in ev_counts.columns:
            ev_counts[col] = 0
    ev_counts["cart_ratio"] = np.where(
        ev_counts["view"] > 0,
        ev_counts["cart"] / ev_counts["view"],
        0.0,
    )
    cart_ratio_df = ev_counts[["user_id", "cart_ratio"]]

    # category_diversity: distinct category_ids across all events
    cat_div = (
        df.groupby("user_id")["category_id"]
        .nunique()
        .reset_index()
        .rename(columns={"category_id": "category_diversity"})
    )

    result = (
        rfm
        .merge(avg_sess,       on="user_id", how="left")
        .merge(cart_ratio_df,  on="user_id", how="left")
        .merge(cat_div,        on="user_id", how="left")
    )
    return result.reset_index(drop=True)


def build_churn_labels(oct_users, nov_users) -> pd.Series:
    """Return a Series indexed by user_id: 1 if churned (Oct-only), else 0.

    Churned = present in oct_users but absent in nov_users.
    """
    nov_set = set(nov_users)
    labels = pd.Series(
        {uid: (0 if uid in nov_set else 1) for uid in sorted(set(oct_users))},
        name="churned",
        dtype=int,
    )
    labels.index.name = "user_id"
    return labels
