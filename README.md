# Candlestick Chart Pattern Classification

> **Status: in progress.** This repository documents the planned pipeline from my project proposal. Code and results will be added as the work progresses.

Classifying geometric patterns in financial candlestick charts with image processing and classical machine learning. The study is about **visual pattern recognition, not price prediction or investment advice**.

## Idea
Generate standardized candlestick chart images from OHLCV market data, clean them with image-processing steps, extract features, and compare classical classifiers. A key question is how much the image-processing stage actually improves classification over raw images.

## Planned pipeline
1. **Data:** historical OHLCV series (e.g. via `yfinance`) cut into sliding windows
2. **Chart generation:** fixed-size candlestick images (e.g. with `mplfinance`)
3. **Labeling:** rule-based, reproducible geometric labeling of the price series, with a manual spot-check sample to measure label reliability
4. **Image processing:** grayscale conversion, thresholding / color masking, erosion and dilation (opening / closing), resizing and normalization
5. **Features:** HOG descriptors plus simple geometric features if needed
6. **Models:** KNN, SVM (linear and RBF) and Random Forest
7. **Evaluation:** accuracy, macro-F1, precision, recall, confusion matrices and per-class metrics

## Planned classes
Double Top · Head and Shoulders · Ascending Triangle · No pattern / Other

## Experiment design
- **Ablation study:** raw grayscale features vs. features from thresholded and morphologically filtered images
- **Leakage control:** train/test split by time blocks or group IDs so overlapping windows never fall on both sides
- **Model selection:** stratified k-fold cross-validation on the training portion only; the test set stays untouched until the end
- **Robustness:** performance across chart scales, instruments and time frames

## Planned tech stack
Python · yfinance · mplfinance · OpenCV / scikit-image · scikit-learn · NumPy · Matplotlib

## Author
Mohammad Abu Odeh · [GitHub](https://github.com/Mohad49)
