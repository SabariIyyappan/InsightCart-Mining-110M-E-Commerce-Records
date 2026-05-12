import numpy as np
import pandas as pd


def clean_events(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of an events DataFrame.

    Steps applied in order:
    1. Reconstruct ``category_code`` from warehouse hierarchy columns
       (``cat_l1``, ``cat_l2``, ``cat_l3``) when the column is absent.
    2. Fill null ``category_code`` via category_id → mode lookup;
       unresolvable nulls → ``"unknown"``.
    3. Fill null ``brand`` with ``"unknown"``.
    4. Drop exact duplicate rows keyed on
       (user_id, user_session, event_time, product_id).
    5. Drop rows where price == 0.
    6. IQR-clip price per category_id (rows kept, values capped).
    7. Cast product_id / category_id / user_id → str; price → float32.
    """
    df = df.copy()

    # ── 1. Reconstruct category_code from warehouse hierarchy columns ─────────
    if "category_code" not in df.columns and "cat_l1" in df.columns:
        # cat_l1 == "unknown" signals an originally-null category_code
        l1 = df["cat_l1"].astype(object).where(df["cat_l1"] != "unknown")
        l2 = df["cat_l2"].astype(object)
        l3 = df["cat_l3"].astype(object)

        code = l1.copy()

        has_l2 = l1.notna() & l2.notna()
        if has_l2.any():
            code.loc[has_l2] = (
                l1.loc[has_l2].astype(str) + "." + l2.loc[has_l2].astype(str)
            )

        has_l3 = has_l2 & l3.notna()
        if has_l3.any():
            code.loc[has_l3] = (
                code.loc[has_l3].astype(str) + "." + l3.loc[has_l3].astype(str)
            )

        df["category_code"] = code

    # ── 2. Fill null category_code via category_id → mode lookup ─────────────
    if "category_code" in df.columns:
        not_null = df["category_code"].notna()
        if not_null.any():
            lookup = (
                df.loc[not_null]
                .groupby("category_id")["category_code"]
                .agg(lambda s: s.mode().iat[0])
            )
            null_mask = df["category_code"].isna()
            if null_mask.any():
                df.loc[null_mask, "category_code"] = (
                    df.loc[null_mask, "category_id"].map(lookup)
                )
        df["category_code"] = df["category_code"].fillna("unknown")

    # ── 3. Fill null brand ────────────────────────────────────────────────────
    df["brand"] = df["brand"].fillna("unknown")

    # ── 4. Drop exact duplicate rows ──────────────────────────────────────────
    dedup_on = [
        c for c in ("user_id", "user_session", "event_time", "product_id")
        if c in df.columns
    ]
    df = df.drop_duplicates(subset=dedup_on)

    # ── 5. Drop zero-price rows ───────────────────────────────────────────────
    df = df[df["price"] > 0].copy()

    # ── 6. IQR-clip price per category_id (vectorized) ───────────────────────
    q1 = df.groupby("category_id")["price"].transform(
        lambda x: x.quantile(0.25)
    )
    q3 = df.groupby("category_id")["price"].transform(
        lambda x: x.quantile(0.75)
    )
    iqr = q3 - q1
    df["price"] = df["price"].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)

    # ── 7. Type casting ───────────────────────────────────────────────────────
    for col in ("product_id", "category_id", "user_id"):
        if col in df.columns:
            df[col] = df[col].astype(str)
    df["price"] = df["price"].astype("float32")

    return df.reset_index(drop=True)
