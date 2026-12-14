# SDS320
Explaining Spatial Variation in Forest Damage Following Storm Burglind (2018)
Project Overview
This project was conducted as part of the SDS320 course. It investigates the relationship between topographic characteristics, forest composition and forest damage following winter storm Burglind on 3 January 2018.

The study area covers approximately 20 km² east of Burgdorf, Switzerland.

Research Question
To what extent do topographic characteristics and forest composition explain the spatial variation in forest damage following winter storm Burglind in January 2018 within a selected study area in Switzerland?

Data
The analysis uses eight raster layers with a spatial resolution of 10 m in the Swiss coordinate reference system LV95 (EPSG:2056):
- Digital Elevation Model (DEM)
- Slope
- Aspect
- Terrain ruggedness
- Vegetation height change
- NDVI change
- NDMI change
- Forest mix rate
Data sources include swissALTI3D, data.geo.admin.ch, opendata.swiss and Sentinel-2 satellite imagery.

Methodology
1. Spatial data preprocessing in QGIS
2. Raster alignment and filtering of invalid pixels
3. Composite damage index calculation using percentile-ranked vegetation height, NDVI and NDMI changes
4. Multiple linear regression and Random Forest regression
5. Spatial train-test splitting using 500 × 500 m blocks
6. Model evaluation and feature importance analysis

Results
Model	R²
Multiple Linear Regression	0.314
Random Forest	0.235

Elevation, forest composition and aspect were identified as the most important predictors by Random Forest. The results suggest that the selected environmental factors partly explain the spatial variation in potential forest damage.
Repository Structure
- forest_damage_analysis.py: Python analysis and modelling
- requirements.txt: Required Python libraries
- data/: Input data documentation
- results/: Maps and figures

How to Run
1. Download or clone this repository.
2. Install the required Python libraries using pip install -r requirements.txt.
3. Obtain and preprocess the input raster datasets.
4. Place the raster files in the data directory and adjust the file paths if necessary.
5. Run python forest_damage_analysis.py.

Limitations
The composite damage index represents relative potential forest damage rather than field-validated storm damage. Local wind measurements were not available, and the forest composition dataset dates from 2023.
Author
Valentina Balsarini — SDS320, 2026
AI Use Statement
ChatGPT was used to support Python coding, debugging, code optimisation and the wording and grammar of the report.
