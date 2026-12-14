#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov  8 20:28:41 2026

@author: valentinabalsarini
"""
import os
import rasterio
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import contextily as ctx
from rasterio.plot import plotting_extent
#%%
from pathlib import Path

project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"
results_folder = project_folder / "results"

results_folder.mkdir(parents=True, exist_ok=True)

files = {
    "DEM": "dem_final.tif",
    "Ruggedness": "ruggedness_finaltif.tif",
    "Slope": "slope_final.tif",
    "Aspect": "aspect_final.tif",
    "Vegetation_Change": "VegetationHeight_Change_final.tif",
    "NDVI_Change": "NDVI_change_final.tif",
    "NDMI_Change": "NDMI_change_final.tif",
    "Forest Mix Rate": "Waldmischungsgrad_2023_clipped.tif"
}

paths = {
    name: data_folder / filename
    for name, filename in files.items()
}
rasters = {}

for name, path in paths.items():

    with rasterio.open(path) as src:

        raster = src.read(1, masked=True).astype(np.float32)
        rasters[name] = raster.filled(np.nan)

        print(name, rasters[name].shape)
        print("NoData:", src.nodata)
#%%
for name, path in paths.items():
    with rasterio.open(path) as src:
        print(f"\n{name}")
        print("CRS:", src.crs)
        print("Resolution:", src.res)
        print("Bounds:", src.bounds)
        print("Transform:", src.transform)

from rasterio.warp import reproject, Resampling

with rasterio.open(paths["DEM"]) as reference:
    target_shape = (reference.height, reference.width)
    target_transform = reference.transform
    target_crs = reference.crs

with rasterio.open(paths["NDVI_Change"]) as src:

    ndvi = np.full(target_shape, np.nan, dtype=np.float32)

    reproject(
        source=src.read(1, masked=True).filled(np.nan),
        destination=ndvi,
        src_transform=src.transform,
        src_crs=src.crs,
        dst_transform=target_transform,
        dst_crs=target_crs,
        resampling=Resampling.bilinear,
        src_nodata=np.nan,
        dst_nodata=np.nan
    )

rasters["NDVI_Change"] = ndvi

with rasterio.open(paths["Forest Mix Rate"]) as src:

    forest_mix = np.full(target_shape, np.nan, dtype=np.float32)

    reproject(
        source=src.read(1, masked=True).astype(np.float32).filled(np.nan),
        destination=forest_mix,
        src_transform=src.transform,
        src_crs=src.crs,
        dst_transform=target_transform,
        dst_crs=target_crs,
        resampling=Resampling.bilinear,
        src_nodata=np.nan,
        dst_nodata=np.nan
    )

rasters["Forest Mix Rate"] = forest_mix
#%%
for name, raster in rasters.items():

    valid_values = raster[np.isfinite(raster)]

    print("\n", name)
    print("Minimum:", np.min(valid_values))
    print("Maximum:", np.max(valid_values))
    print("Mean:", np.mean(valid_values))
    print("Valid pixels:", len(valid_values))
#%%
height_change = rasters["Vegetation_Change"]

height_loss = np.maximum(0, -height_change)

rasters["Height_Loss"] = height_loss

print("Height loss minimum:", np.nanmin(height_loss))
print("Height loss maximum:", np.nanmax(height_loss))

#%% DAMAGE INDEX
valid = (
    np.isfinite(rasters["Vegetation_Change"]) &
    np.isfinite(rasters["NDVI_Change"]) &
    np.isfinite(rasters["NDMI_Change"])
)

height_loss = -rasters["Vegetation_Change"][valid]
ndvi_loss = -rasters["NDVI_Change"][valid]
ndmi_loss = -rasters["NDMI_Change"][valid]

height_rank = pd.Series(height_loss).rank(pct=True)
ndvi_rank = pd.Series(ndvi_loss).rank(pct=True)
ndmi_rank = pd.Series(ndmi_loss).rank(pct=True)

damage_index = (
    height_rank + ndvi_rank + ndmi_rank
) / 3

damage_raster = np.full(
    rasters["DEM"].shape, np.nan, dtype=np.float32
)

damage_raster[valid] = damage_index.to_numpy()

print("Valid pixels:", valid.sum())
print("Minimum:", np.nanmin(damage_raster))
print("Maximum:", np.nanmax(damage_raster))
print("Mean:", np.nanmean(damage_raster))

#%% DAMAGE INDEX WITH SATELLITE BASEMAP
valid = (
    np.isfinite(rasters["Vegetation_Change"]) &
    np.isfinite(rasters["NDVI_Change"]) &
    np.isfinite(rasters["NDMI_Change"]) &
    np.isfinite(rasters["DEM"]) &
    np.isfinite(rasters["Slope"]) &
    np.isfinite(rasters["Aspect"]) &
    np.isfinite(rasters["Ruggedness"]) &
    np.isfinite(rasters["Forest Mix Rate"]) &
    (rasters["Forest Mix Rate"] >= 0) &
    (rasters["Forest Mix Rate"] <= 100)
)

print("Number of valid pixels:", valid.sum())

# Reverse direction: negative changes indicate greater potential damage
height_loss = -rasters["Vegetation_Change"][valid]
ndvi_loss = -rasters["NDVI_Change"][valid]
ndmi_loss = -rasters["NDMI_Change"][valid]

# Calculating percentile ranks
height_rank = pd.Series(height_loss).rank(pct=True)
ndvi_rank = pd.Series(ndvi_loss).rank(pct=True)
ndmi_rank = pd.Series(ndmi_loss).rank(pct=True)

# Calculating composite damage index
damage_index = (
    height_rank + ndvi_rank + ndmi_rank
) / 3

damage_raster = np.full(
    rasters["DEM"].shape, np.nan, dtype=np.float32
)

damage_raster[valid] = damage_index.to_numpy()

print("Minimum:", np.nanmin(damage_raster))
print("Maximum:", np.nanmax(damage_raster))
print("Mean:", np.nanmean(damage_raster))
print("Median:", np.nanmedian(damage_raster))

with rasterio.open(paths["DEM"]) as src:
    extent = plotting_extent(src)
    crs = src.crs

fig, ax = plt.subplots(figsize=(10, 8))

# Sets NoData pixels to transparent
cmap = plt.get_cmap("YlOrRd").copy()
cmap.set_bad(alpha=0)

# Plots composite damage index
im = ax.imshow(
    damage_raster,
    extent=extent,
    cmap=cmap,
    alpha=0.65,
    vmin=0,
    vmax=1,
    zorder=2
)

# Adding satellite basemap
ctx.add_basemap(
    ax,
    crs=crs.to_string(),
    source=ctx.providers.Esri.WorldImagery,
    zorder=1
)

fig.colorbar(
    im,
    ax=ax,
    label="Composite Damage Index",
    shrink=0.7
)

ax.set_title("Composite Vegetation Damage Index – Storm Burglind")
ax.set_axis_off()

plt.tight_layout()
plt.savefig(
    results_folder / "Damage_Index_Satellite.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

#%% PIXEL LEVEL DATA FRAME
df = pd.DataFrame({
    "Damage_Index": damage_index.to_numpy(),
    "DEM": rasters["DEM"][valid],
    "Slope": rasters["Slope"][valid],
    "Aspect": rasters["Aspect"][valid],
    "Ruggedness": rasters["Ruggedness"][valid],
    "Forest Mix Rate": rasters["Forest Mix Rate"][valid]
})

df["Aspect_sin"] = np.sin(np.radians(df["Aspect"]))
df["Aspect_cos"] = np.cos(np.radians(df["Aspect"]))

df = df.drop(columns=["Aspect"])

print(df.head())
print(df.shape)
print(df.describe())
df.to_csv(
    results_folder / "Burglind_damage_dataset.csv",
    index=False
)

#%% 
rows, cols = np.where(valid)

df = pd.DataFrame({
    "Damage_Index": damage_index.to_numpy(),
    "DEM": rasters["DEM"][valid],
    "Slope": rasters["Slope"][valid],
    "Ruggedness": rasters["Ruggedness"][valid],
    "Aspect": rasters["Aspect"][valid],
    "Forest Mix Rate": rasters["Forest Mix Rate"][valid],
    "row": rows,
    "col": cols
})

df["Aspect_sin"] = np.sin(np.radians(df["Aspect"]))
df["Aspect_cos"] = np.cos(np.radians(df["Aspect"]))
df = df.drop(columns=["Aspect"])

# Assigning spatial blocks (50 pixels = 500 m at 10 m resolution)
block_size = 50

df["spatial_block"] = (
    (df["row"] // block_size).astype(str) + "_" +
    (df["col"] // block_size).astype(str)
)

print("Number of spatial blocks:", df["spatial_block"].nunique())

#%% To ensure pixels from same spatial block are not in both training AND test datasets --> assigns 80% of blocks to training and 20% test
from sklearn.model_selection import GroupShuffleSplit

features = [
    "DEM",
    "Slope",
    "Ruggedness",
    "Aspect_sin",
    "Aspect_cos",
    "Forest Mix Rate"
]

X = df[features]
y = df["Damage_Index"]

# Spatial train/test split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=df["spatial_block"])
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))

#%% Fitting models (with 300 trees and min. leaf size 5 as initial setting)
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

rf_model = RandomForestRegressor(
    n_estimators=300,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

#%% Model performance evaluation
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

linear_pred = linear_model.predict(X_test)
rf_pred = rf_model.predict(X_test)

def evaluate_model(y_true, predictions):
    return {
        "R2": r2_score(y_true, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_true, predictions)),
        "MAE": mean_absolute_error(y_true, predictions)
    }

# Result comparison
results = pd.DataFrame({
    "Linear Regression": evaluate_model(y_test, linear_pred),
    "Random Forest": evaluate_model(y_test, rf_pred)
})

print(results)

#%% Random Forest Feature Importance
importance = pd.Series(
    rf_model.feature_importances_,
    index=features
)

# Combining sine and cosine importance into one Aspect variable
importance_combined = pd.Series({
    "DEM": importance["DEM"],
    "Slope": importance["Slope"],
    "Ruggedness": importance["Ruggedness"],
    "Aspect": importance["Aspect_sin"] + importance["Aspect_cos"],
    "Forest Mix Rate": importance["Forest Mix Rate"]
}).sort_values(ascending=False)

print("Random Forest Feature Importance:")
print(importance_combined)

# Feature importance
importance_combined.plot(
    kind="bar",
    figsize=(8, 5),
    title="Random Forest Feature Importance"
)

plt.ylabel("Importance")
plt.xlabel("Predictor")
plt.tight_layout()
plt.show()

#%%
#Linear Regression Coefficients

coefficients = pd.Series(
    linear_model.coef_,
    index=features
)

print("Linear Regression Coefficients:")
print(coefficients)

print("Intercept:", linear_model.intercept_)

