# 🚀 Quick Setup Instructions

## Prerequisites

- Python 3.8 or higher
- Internet connection (for dataset download)

## Step-by-Step Setup

### 1. Install Dependencies

Open terminal/command prompt in the project folder and run:

```bash
pip install -r requirements.txt
```

This will install:
- numpy
- pandas
- scikit-learn
- **kagglehub** (for automatic Kaggle dataset download)
- Optional: jupyter, matplotlib, seaborn

### 2. Run the Machine Learning Analysis

```bash
python ml_model_analysis.py
```

**What happens:**
- ✅ Automatically downloads UCI Heart Disease Dataset from Kaggle
- ✅ Trains 3 models (Logistic Regression, Random Forest, Gradient Boosting)
- ✅ Computes all metrics (Accuracy, Precision, Recall, F1, Confusion Matrix)
- ✅ Analyzes fairness across demographics (Gender & Age)
- ✅ Generates Model Card as DataFrame
- ✅ Creates Risk Register with RPN calculations
- ✅ Exports everything to JSON and CSV files

**Generated Files:**
- `model_results.json` - Complete results for dashboard
- `model_card.csv` - Model Card documentation
- `risk_register.csv` - Risk assessment with RPN

### 3. Open the Dashboard

Simply double-click `index.html` or run:

```bash
# Windows
start index.html

# Mac
open index.html

# Linux
xdg-open index.html
```

### 4. Explore the Dashboard

1. **Landing Page** (`index.html`) - Beautiful overview
2. **Click "Launch Dashboard"** - Opens main analytics dashboard
3. **5 Interactive Sections:**
   - 📊 Overview - Key metrics and performance comparison
   - 🎯 Model Comparison - Confusion matrices and detailed analysis
   - ⚖️ Fairness Analysis - Demographic subgroup performance
   - 🛡️ Risk Register - Risk priority matrix and mitigation
   - 📋 Model Card - Complete documentation

### 5. View Executive Summary

Click "Executive Summary" button or open `one-pager.html` directly.

Professional one-page document with:
- Model performance summary
- Fairness analysis results
- Complete risk register
- Ethical considerations
- Recommendations

**Print-ready**: Click the Print button to export as PDF!

---

## Troubleshooting

### Issue: "kagglehub" not found

**Solution:**
```bash
pip install kagglehub
```

### Issue: Dataset download fails

**Don't worry!** The script automatically falls back to a synthetic dataset that mimics the real UCI Heart Disease data. All features and analysis will work normally.

### Issue: Python script runs but no JSON file created

**Check:**
- Look for error messages in the terminal
- Ensure you have write permissions in the folder
- The script should print progress messages

### Issue: Dashboard shows sample data

**This is normal if:**
- You haven't run the Python script yet
- The `model_results.json` file isn't in the same folder
- The dashboard includes fallback sample data for demo purposes

**Solution:** Run `python ml_model_analysis.py` first.

---

## File Structure After Setup

```
AIO-Class/
├── index.html                  ✅ Landing page
├── dashboard.html              ✅ Main dashboard
├── one-pager.html             ✅ Executive summary
├── ml_model_analysis.py       ✅ ML pipeline
├── requirements.txt           ✅ Dependencies
├── README.md                  ✅ Full documentation
├── SETUP_INSTRUCTIONS.md      ✅ This file
│
├── model_results.json         📊 Generated after running Python script
├── model_card.csv            📊 Generated after running Python script
└── risk_register.csv         📊 Generated after running Python script
```

---

## Expected Results

### Model Performance (Actual UCI Dataset)

The actual performance depends on the real data, but you should expect:

- **Accuracy**: 80-90%
- **Precision**: 80-90%
- **Recall**: 75-90%
- **F1 Score**: 80-90%

### Files Generated

After running the Python script, you'll see output like:

```
============================================================
AI IN OPERATIONS - MODEL CARD & RISK REGISTER
Heart Disease Prediction Analysis
============================================================

Loading UCI Heart Disease Dataset from Kaggle...
Downloading dataset from Kaggle...
Dataset downloaded to: [path]
Loading data from: heart.csv
Dataset shape: (303, 14)
...

Training models...
Training Logistic Regression...
  Accuracy: 0.8525
  Precision: 0.8462
  Recall: 0.8800
  F1 Score: 0.8628
...

Analysis Complete!
```

---

## Quick Commands Reference

```bash
# Install everything
pip install -r requirements.txt

# Run ML analysis
python ml_model_analysis.py

# Open dashboard (Windows)
start index.html

# Check installed packages
pip list | grep -E "numpy|pandas|scikit|kaggle"

# Reinstall if needed
pip install -r requirements.txt --upgrade
```

---

## Tips for Best Experience

1. **Run Python script first** to get real data in dashboard
2. **Use Chrome/Edge** for best dashboard experience
3. **Print one-pager** for presentation/submission
4. **Fullscreen mode** for better dashboard visualization
5. **Mobile friendly** - works on tablets and phones

---

## What's Included

✅ **3 ML Models**: Logistic Regression, Random Forest, Gradient Boosting  
✅ **Real UCI Dataset**: Automatic download from Kaggle  
✅ **15+ Interactive Charts**: ECharts visualizations  
✅ **Model Card**: Complete documentation as DataFrame  
✅ **Risk Register**: 7 risks with RPN calculations  
✅ **Fairness Analysis**: Gender & age subgroup performance  
✅ **Executive Summary**: Professional one-pager  
✅ **Ethical Reflection**: Comprehensive analysis  

---

## Need Help?

1. **Read README.md** for full documentation
2. **Check terminal output** for error messages
3. **Verify file permissions** in the folder
4. **Try synthetic data** if Kaggle download fails (automatic fallback)

---

**Ready to start? Run `python ml_model_analysis.py` now!** 🚀

---

*Last Updated: January 16, 2026*
