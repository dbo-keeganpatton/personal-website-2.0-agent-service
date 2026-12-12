# Dark Oura

Category: Data Engineering

Self-service analytics pipeline for the Oura Ring biometric tracker. Pulls data via the V2 API and visualises sleep, stress, and activity metrics in a Streamlit app.

Technologies: Python, Streamlit, Data Viz

## Purpose

Automated self-service analytics pipeline using the Oura Ring V2 API and Streamlit. The user obtains an API token from Oura directly. Secrets are used for the API call but are never stored.

(Image: Oura API token input screen)

## App UX Flow

Biometric data is extracted via Ourapi.py, a custom package I built that standardises programmatic extraction from the Oura Ring V2 API. Data is processed with pandas, stored in memory, and visualised across three categories: sleep, stress, and activity. Users define a custom time frame on extraction.

(Image: Dark Oura app dashboard showing biometric data)
