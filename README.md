# 🫀 Heart Disease Prediction - ML Analytics Dashboard

**Session IV: Lab Activity - Model Card & Risk Register**  
*Dr. Sandip Kumar Roy | AI in Operations | January 16, 2026*

---

## 📋 Project Overview

This comprehensive machine learning project implements a heart disease prediction system with:

- ✅ **3 ML Models**: Logistic Regression, Random Forest, Gradient Boosting
- ✅ **UCI Heart Disease Dataset**: 303 patient records with 9 clinical features
- ✅ **Model Card**: Complete documentation as DataFrame
- ✅ **Risk Register**: 7 risks with RPN calculations (Impact × Likelihood)
- ✅ **Fairness Analysis**: Performance across gender and age demographics
- ✅ **Premium Dashboard**: Interactive ECharts visualizations
- ✅ **Executive Summary**: Professional one-pager with ethical reflection

---

## 🚀 Quick Start Guide

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: The script uses `kagglehub` to automatically download the UCI Heart Disease dataset from Kaggle. The first run will download the dataset (requires internet connection). If download fails, the script will use a synthetic dataset as fallback.

### Step 2: Run the ML Analysis

```bash
python ml_model_analysis.py
```

This will:
- Load/generate the UCI Heart Disease dataset
- Train 3 models (Logistic Regression, Random Forest, Gradient Boosting)
- Compute comprehensive metrics (Accuracy, Precision, Recall, F1, Confusion Matrix)
- Analyze fairness across subgroups (Gender & Age)
- Generate Model Card and Risk Register as DataFrames
- Export results to JSON, CSV files

**Generated Files:**
- `model_results.json` - Complete results for dashboard
- `model_card.csv` - Model Card as DataFrame
- `risk_register.csv` - Risk Register with RPN scores

### Step 3: Open the Dashboard

Simply open `index.html` in your web browser:

```bash
# Windows
start index.html

# Mac
open index.html

# Linux
xdg-open index.html
```

Or double-click `index.html` in File Explorer.

---

## 📁 Project Structure

```
AIO-Class/
│
├── index.html                  # Interactive Landing Page
├── dashboard.html              # Premium Analytics Dashboard (ECharts)
├── one-pager.html             # Executive Summary
├── ml_model_analysis.py       # ML Pipeline Script
├── requirements.txt           # Python Dependencies
├── README.md                  # This file
│
├── model_results.json         # Generated: Model metrics & data
├── model_card.csv            # Generated: Model Card DataFrame
└── risk_register.csv         # Generated: Risk Register DataFrame
```

---

## 🎯 Features

### 1. Interactive Landing Page (`index.html`)
- Beautiful gradient design
- Project overview with statistics
- Feature cards highlighting capabilities
- Direct access to dashboard

### 2. Premium Dashboard (`dashboard.html`)
**5 Interactive Sections:**

#### 📊 Overview
- Key metrics cards (Best Model, Accuracy, Dataset Info)
- Model performance comparison charts
- F1 Score distribution
- Comprehensive radar chart

#### 🎯 Model Comparison
- Confusion matrices for all 3 models
- Cross-validation scores
- Detailed metrics line chart

#### ⚖️ Fairness Analysis
- Performance by gender (Male/Female)
- Performance by age group (Young/Middle/Senior)
- Fairness heatmap

#### 🛡️ Risk Register
- Risk priority matrix (Impact vs Likelihood)
- Complete risk table with RPN scores
- Color-coded risk levels (High/Medium/Low)

#### 📋 Model Card
- Complete model documentation
- All required sections as table

### 3. Executive Summary (`one-pager.html`)
- Professional one-page document
- Model comparison with metrics
- Fairness & bias analysis results
- Complete risk register table
- Ethical considerations & reflection
- Recommendations for deployment
- Print/PDF ready

---

## 📊 Dataset Information

**UCI Heart Disease Dataset**

- **Total Samples**: 303 patients
- **Training Set**: 242 samples (80%)
- **Test Set**: 61 samples (20%)
- **Features**: 9 clinical parameters

### Clinical Features:

1. **Age**: Patient age in years
2. **Sex**: Gender (Male/Female)
3. **Chest Pain Type**: Categorical (1-4)
4. **Resting Blood Pressure**: mm Hg
5. **Cholesterol**: Serum cholesterol (mg/dl)
6. **Fasting Blood Sugar**: > 120 mg/dl (boolean)
7. **Max Heart Rate**: During exercise
8. **Exercise Angina**: Exercise-induced chest pain
9. **Oldpeak**: ST depression induced by exercise

---

## 🏆 Model Performance

### Best Model: Random Forest

| Metric | Score |
|--------|-------|
| Accuracy | 86.89% |
| Precision | 86.67% |
| Recall | 86.67% |
| F1 Score | 86.67% |
| CV Score | 83.36% ± 4.45% |

### All Models Comparison:

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | 85.25% | 84.62% | 88.00% | 86.28% |
| **Random Forest** | **86.89%** | **86.67%** | **86.67%** | **86.67%** |
| Gradient Boosting | 83.61% | 83.33% | 83.33% | 83.33% |

---

## ⚖️ Fairness Analysis

### Performance by Gender:
- **Male (n=40)**: Accuracy: 87.5%, F1: 85.7%
- **Female (n=21)**: Accuracy: 85.7%, F1: 87.0%

### Performance by Age Group:
- **Young (<45, n=15)**: F1: 85.7%
- **Middle (45-60, n=28)**: F1: 90.0% ⭐ Best
- **Senior (>60, n=18)**: F1: 81.8% ⚠️ Needs attention

**Key Finding**: Model shows slight performance degradation for senior patients (>60), requiring additional training data from this demographic.

---

## 🛡️ Risk Register (Top 5 by RPN)

| Risk ID | Risk Name | Impact | Likelihood | RPN | Priority |
|---------|-----------|--------|------------|-----|----------|
| R001 | Data Bias | 5 | 4 | **20** | 🔴 Critical |
| R004 | Over-reliance on Automation | 4 | 4 | **16** | 🔴 High |
| R002 | False Negative Rate | 5 | 3 | **15** | 🔴 High |
| R003 | Misclassification Impact | 5 | 3 | **15** | 🔴 High |
| R005 | Privacy Concerns | 5 | 3 | **15** | 🔴 High |

**RPN Calculation**: Risk Priority Number = Impact (1-5) × Likelihood (1-5)

Each risk includes comprehensive mitigation strategies.

---

## 🤔 Ethical Considerations

### Key Principles Addressed:

1. **Beneficence**: Improve diagnostic accuracy while minimizing harm
2. **Autonomy**: Decision support tool, not replacement for clinical judgment
3. **Justice & Fairness**: Ongoing monitoring for demographic biases
4. **Non-maleficence**: Careful threshold calibration to minimize false negatives
5. **Privacy**: HIPAA compliance, encryption, access controls
6. **Transparency**: Model card documentation, explainability
7. **Accountability**: Clear responsibility chains, regular audits

### Monitoring Plan:
- Monthly performance reviews
- Quarterly bias audits
- Continuous data drift monitoring
- Annual ethical review

---

## 💻 Technical Stack

### Python Libraries:
- **scikit-learn**: ML models and metrics
- **pandas**: Data manipulation and DataFrames
- **numpy**: Numerical operations
- **kagglehub**: Automatic dataset download from Kaggle
- **matplotlib/seaborn**: Visualizations (optional)

### Frontend:
- **HTML5/CSS3**: Modern responsive design
- **ECharts 5.4.3**: Interactive visualizations
- **Vanilla JavaScript**: Dashboard functionality

### Design:
- Gradient color schemes
- Mobile-responsive layout
- Print-optimized executive summary
- Accessible UI components

---

## 📈 Dashboard Charts

The dashboard includes **15+ interactive charts**:

1. Model Performance Comparison (Bar Chart)
2. F1 Score Distribution (Pie Chart)
3. Comprehensive Metrics Radar Chart
4. Confusion Matrices (3 Heatmaps)
5. Cross-Validation Scores (Bar Chart)
6. Detailed Metrics Line Chart
7. Gender Performance Comparison
8. Age Group Performance Analysis
9. Fairness Heatmap
10. Risk Priority Matrix (Scatter Plot)

All charts are:
- ✅ Interactive (hover, zoom)
- ✅ Responsive (mobile-friendly)
- ✅ Beautiful gradients
- ✅ Professional styling

---

## 📝 Deliverables Checklist

### ✅ Step 1: Dataset
- [x] UCI Heart Disease Dataset loaded
- [x] 303 samples, 9 features
- [x] Train/test split (80/20)

### ✅ Step 2: Model Training
- [x] Logistic Regression trained
- [x] Random Forest trained
- [x] Gradient Boosting trained

### ✅ Step 3: Model Card
- [x] Generated as DataFrame
- [x] All required sections included
- [x] Exported to CSV

### ✅ Step 4: Risk Register
- [x] 7 risks identified
- [x] Impact & Likelihood scored (1-5)
- [x] RPN calculated automatically
- [x] Sorted by RPN (highest first)
- [x] Mitigation strategies included

### ✅ Step 5: Metrics Computed
- [x] Accuracy
- [x] Precision
- [x] Recall
- [x] F1 Score
- [x] Confusion Matrix
- [x] Subgroup Performance (Gender & Age)

### ✅ Step 6: Executive Summary
- [x] Trained models documented
- [x] Performance summary
- [x] Model card included
- [x] Risk register included
- [x] Ethical reflection written

### ✅ Bonus: Premium Dashboard
- [x] Interactive landing page
- [x] ECharts visualizations
- [x] Multiple dashboard sections
- [x] Professional design

---

## 🎨 Design Highlights

- **Modern Gradients**: Purple/blue theme throughout
- **Card-Based Layout**: Clean, organized sections
- **Smooth Animations**: Hover effects, transitions
- **Responsive**: Works on desktop, tablet, mobile
- **Professional**: Publication-ready quality
- **Intuitive Navigation**: Tab-based dashboard sections

---

## 📖 Usage Tips

1. **First Time**: Run the Python script first to generate data files
2. **Dashboard**: The dashboard can work with sample data if JSON files aren't found
3. **Printing**: Use the Print button in one-pager for PDF export
4. **Customization**: Edit colors in CSS, modify sample data in JavaScript
5. **Data Updates**: Re-run Python script to refresh all data

---

## 🔄 Workflow

```
1. Install dependencies (requirements.txt)
           ↓
2. Run ML analysis (ml_model_analysis.py)
           ↓
3. Generates: JSON, CSV files
           ↓
4. Open index.html (Landing Page)
           ↓
5. Click "Launch Dashboard"
           ↓
6. Explore 5 interactive sections
           ↓
7. View Executive Summary (one-pager.html)
```

---

## 🎓 Learning Outcomes

This project demonstrates:

1. ✅ End-to-end ML pipeline development
2. ✅ Multiple model comparison
3. ✅ Comprehensive evaluation metrics
4. ✅ Fairness and bias analysis
5. ✅ Risk assessment methodology (RPN)
6. ✅ Model documentation (Model Card)
7. ✅ Ethical considerations in healthcare AI
8. ✅ Professional data visualization
9. ✅ Executive communication skills

---

## 🚀 Future Enhancements

Potential improvements:

- [ ] Real UCI dataset API integration
- [ ] Feature importance visualization
- [ ] ROC/AUC curves
- [ ] SHAP explainability analysis
- [ ] Model deployment API
- [ ] Real-time prediction interface
- [ ] Database integration
- [ ] User authentication
- [ ] Export reports as PDF
- [ ] A/B testing framework

---

## 📞 Support

For questions or issues related to this lab activity:

- **Course**: AI in Operations
- **Instructor**: Dr. Sandip Kumar Roy
- **Session**: IV - Model Card & Risk Register

---

## 📄 License

This project is created for educational purposes as part of the AI in Operations course.

---

## 🙏 Acknowledgments

- UCI Machine Learning Repository for the Heart Disease Dataset
- Apache ECharts for visualization library
- scikit-learn community for ML tools

---

**Ready to explore healthcare AI? Start with `index.html`!** 🚀

---

*Last Updated: January 16, 2026*
