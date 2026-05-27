# app.py
import streamlit as st
import polars as pl

dataset = "netztest2024-2026.parquet"
needed_columns = ['open_uuid', 'cat_technology', 'network_type', 'lat', 'long', 'country_location', 'download_kbit', 'upload_kbit', 'ping_ms', 'lte_rsrp', 'lte_rsrq', 'implausible', 'signal_strength', 'land_cover', 'cell_area_code', 'cell_location_id']

df = pl.read_parquet(dataset)
df = df.filter(
    pl.col("signal_strength").is_not_null() &
    pl.col("cell_location_id").is_not_null()
    )
df = df.select(needed_columns)

st.set_page_config(page_title="rrt open data", layout="wide")

st.title("DataFrame Viewer")

# Example: load your dataframe (replace with your own loading code)
# df = pl.read_parquet("data.parquet")
# df = pl.read_csv("data.csv")

# If you already have df in code, just keep it as a Polars DataFrame:
# df: pl.DataFrame = ...

# --- Display ---
# Streamlit displays best via pandas. For large dataframes, consider limiting rows first.

st.subheader("Data (Polars)")
st.dataframe(df.to_pandas(), use_container_width=True)

st.subheader("Schema")
st.code(str(df.schema), language="text")

st.subheader("Summary / describe()")
st.dataframe(df.describe().to_pandas(), use_container_width=True)