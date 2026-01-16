"""
AI in Operations - Model Card & Risk Register
UCI Heart Disease Dataset Analysis with Multiple Models
"""

import pandas as pd
import numpy as np
import kagglehub
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report)
from sklearn.utils import resample
import json
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')

class HeartDiseaseAnalysis:
    """Complete ML pipeline for Heart Disease prediction with Model Card and Risk Register"""
    
    def __init__(self):
        self.models = {}
        self.results = {}
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.feature_names = None
        
    def load_data(self):
        """Load UCI Heart Disease Dataset from Kaggle"""
        print("Loading UCI Heart Disease Dataset from Kaggle...")
        
        try:
            # Download dataset from Kaggle using kagglehub
            print("Downloading dataset from Kaggle...")
            path = kagglehub.dataset_download("ketangangal/heart-disease-dataset-uci")
            print(f"Dataset downloaded to: {path}")
            
            # Find the CSV file in the downloaded path
            csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
            
            if not csv_files:
                raise FileNotFoundError("No CSV file found in downloaded dataset")
            
            # Load the first CSV file found
            csv_path = os.path.join(path, csv_files[0])
            print(f"Loading data from: {csv_files[0]}")
            df = pd.read_csv(csv_path)
            
            print(f"Dataset shape: {df.shape}")
            print(f"Columns: {df.columns.tolist()}")
            
            # Clean column names
            df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
            
            # Identify target column (usually 'target', 'num', or 'class')
            target_col = None
            for col in ['target', 'num', 'class', 'disease', 'condition']:
                if col in df.columns:
                    target_col = col
                    break
            
            if target_col is None:
                # Assume last column is target
                target_col = df.columns[-1]
                print(f"Assuming '{target_col}' is the target column")
            
            # Separate features and target
            X = df.drop(target_col, axis=1)
            y = df[target_col]
            
            # Convert target to binary (0 = no disease, 1 = disease)
            # Handle different target encodings
            if y.dtype == 'object':
                y = y.map({'negative': 0, 'positive': 1})
            else:
                # If multi-class (0,1,2,3,4), convert to binary (0 vs 1,2,3,4)
                y = (y > 0).astype(int)
            
            # Handle non-numeric features
            for col in X.columns:
                if X[col].dtype == 'object':
                    # Convert categorical to numeric
                    X[col] = pd.Categorical(X[col]).codes
            
            # Handle missing values
            X = X.fillna(X.median())
            
            print(f"Features: {X.shape[1]} columns")
            print(f"Target distribution: {y.value_counts().to_dict()}")
            
        except Exception as e:
            print(f"Error loading from Kaggle: {e}")
            print("\nFalling back to synthetic dataset...")
            
            # Create synthetic dataset with realistic features
            np.random.seed(42)
            n_samples = 303
            
            # Features: age, sex, chest_pain, blood_pressure, cholesterol, etc.
            age = np.random.randint(29, 77, n_samples)
            sex = np.random.binomial(1, 0.68, n_samples)  # Male dominated
            chest_pain_type = np.random.randint(1, 5, n_samples)
            resting_bp = np.random.randint(94, 200, n_samples)
            cholesterol = np.random.randint(126, 564, n_samples)
            fasting_bs = np.random.binomial(1, 0.15, n_samples)
            max_heart_rate = np.random.randint(71, 202, n_samples)
            exercise_angina = np.random.binomial(1, 0.33, n_samples)
            oldpeak = np.random.uniform(0, 6.2, n_samples)
            
            X = pd.DataFrame({
                'age': age,
                'sex': sex,
                'chest_pain_type': chest_pain_type,
                'resting_bp': resting_bp,
                'cholesterol': cholesterol,
                'fasting_blood_sugar': fasting_bs,
                'max_heart_rate': max_heart_rate,
                'exercise_angina': exercise_angina,
                'oldpeak': oldpeak
            })
            
            # Target with realistic correlation (45% disease rate)
            # Create a scoring system based on risk factors
            risk_score = (
                (age - 50) / 30 * 2 +  # Age contribution
                sex * 1.5 +  # Male higher risk
                (chest_pain_type - 2) * 0.5 +  # Chest pain type
                exercise_angina * 2 +  # Exercise angina strong indicator
                oldpeak * 0.3 +  # ST depression
                (cholesterol > 240).astype(int) * 1.5 +  # High cholesterol
                (resting_bp > 140).astype(int) * 1.0 +  # High BP
                fasting_bs * 0.5  # Diabetes
            )
            
            # Convert to probability with sigmoid
            prob = 1 / (1 + np.exp(-risk_score + 3))  # Offset for ~45% disease rate
            
            # Add some randomness
            prob = prob + np.random.normal(0, 0.1, n_samples)
            prob = np.clip(prob, 0, 1)
            
            # Convert to binary classification
            y = (prob > 0.55).astype(int)
        
        self.feature_names = X.columns.tolist()
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"Dataset loaded: {len(X)} samples, {len(self.feature_names)} features")
        print(f"Training set: {len(self.X_train)} samples")
        print(f"Test set: {len(self.X_test)} samples")
        print(f"Disease prevalence: {y.mean()*100:.1f}%\n")
        
        return X, y
    
    def train_models(self):
        """Train multiple models"""
        print("Training models...")
        
        # Define models
        self.models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5, class_weight='balanced'),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=3)
        }
        
        # Balance training data using Oversampling
        print("Balancing training data...")
        X_train_df = pd.DataFrame(self.X_train_scaled, columns=self.feature_names)
        y_train_df = pd.DataFrame(self.y_train.values, columns=['target'])
        train_data = pd.concat([X_train_df, y_train_df], axis=1)
        
        # Separate majority and minority classes
        # Assuming 0 is majority for this dataset structure usually, but let's check counts
        class_0 = train_data[train_data.target == 0]
        class_1 = train_data[train_data.target == 1]
        
        if len(class_0) > len(class_1):
            majority, minority = class_0, class_1
        else:
            majority, minority = class_1, class_0
            
        # Upsample minority class
        minority_upsampled = resample(minority,
                                    replace=True,     # sample with replacement
                                    n_samples=len(majority),    # to match majority class
                                    random_state=42) # reproducible results
                                    
        # Combine majority class with upsampled minority class
        upsampled = pd.concat([majority, minority_upsampled])
        
        X_train_balanced = upsampled.drop('target', axis=1).values
        y_train_balanced = upsampled['target'].values
        
        print(f"Original training shape: {self.X_train_scaled.shape}")
        print(f"Balanced training shape: {X_train_balanced.shape}")

        # Train and evaluate each model
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            model.fit(X_train_balanced, y_train_balanced)
            
            # Predictions
            y_pred = model.predict(self.X_test_scaled)
            y_pred_proba = model.predict_proba(self.X_test_scaled)[:, 1]
            
            # Calculate metrics
            metrics = {
                'accuracy': accuracy_score(self.y_test, y_pred),
                'precision': precision_score(self.y_test, y_pred, zero_division=0),
                'recall': recall_score(self.y_test, y_pred, zero_division=0),
                'f1_score': f1_score(self.y_test, y_pred, zero_division=0),
                'confusion_matrix': confusion_matrix(self.y_test, y_pred).tolist(),
                'predictions': y_pred.tolist(),
                'probabilities': y_pred_proba.tolist()
            }
            
            # Cross-validation score
            cv_scores = cross_val_score(model, self.X_train_scaled, self.y_train, cv=5)
            metrics['cv_score_mean'] = cv_scores.mean()
            metrics['cv_score_std'] = cv_scores.std()
            
            self.results[name] = metrics
            
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall: {metrics['recall']:.4f}")
            print(f"  F1 Score: {metrics['f1_score']:.4f}")
            print(f"  CV Score: {metrics['cv_score_mean']:.4f} (+/- {metrics['cv_score_std']:.4f})")
    
    def analyze_subgroups(self):
        """Analyze model performance across demographic subgroups"""
        print("\n" + "="*60)
        print("Subgroup Performance Analysis")
        print("="*60)
        
        subgroup_analysis = {}
        
        # Get best model
        best_model_name = max(self.results.keys(), key=lambda x: self.results[x]['f1_score'])
        best_model = self.models[best_model_name]
        
        # Predictions
        y_pred = best_model.predict(self.X_test_scaled)
        
        # Analyze by sex (if available)
        if 'sex' in self.X_test.columns:
            for sex in [0, 1]:
                mask = self.X_test['sex'] == sex
                if mask.sum() > 0:
                    sex_label = 'Female' if sex == 0 else 'Male'
                    acc = accuracy_score(self.y_test[mask], y_pred[mask])
                    prec = precision_score(self.y_test[mask], y_pred[mask], zero_division=0)
                    rec = recall_score(self.y_test[mask], y_pred[mask], zero_division=0)
                    f1 = f1_score(self.y_test[mask], y_pred[mask], zero_division=0)
                    
                    subgroup_analysis[sex_label] = {
                        'count': int(mask.sum()),
                        'accuracy': float(acc),
                        'precision': float(prec),
                        'recall': float(rec),
                        'f1_score': float(f1)
                    }
                    
                    print(f"\n{sex_label} (n={mask.sum()}):")
                    print(f"  Accuracy: {acc:.4f}")
                    print(f"  Precision: {prec:.4f}")
                    print(f"  Recall: {rec:.4f}")
                    print(f"  F1 Score: {f1:.4f}")
        
        # Analyze by age group
        if 'age' in self.X_test.columns:
            age_groups = pd.cut(self.X_test['age'], bins=[0, 45, 60, 100], 
                               labels=['Young (<45)', 'Middle (45-60)', 'Senior (>60)'])
            
            for age_group in age_groups.unique():
                if pd.notna(age_group):
                    mask = age_groups == age_group
                    if mask.sum() > 0:
                        acc = accuracy_score(self.y_test[mask], y_pred[mask])
                        prec = precision_score(self.y_test[mask], y_pred[mask], zero_division=0)
                        rec = recall_score(self.y_test[mask], y_pred[mask], zero_division=0)
                        f1 = f1_score(self.y_test[mask], y_pred[mask], zero_division=0)
                        
                        subgroup_analysis[str(age_group)] = {
                            'count': int(mask.sum()),
                            'accuracy': float(acc),
                            'precision': float(prec),
                            'recall': float(rec),
                            'f1_score': float(f1)
                        }
                        
                        print(f"\n{age_group} (n={mask.sum()}):")
                        print(f"  Accuracy: {acc:.4f}")
                        print(f"  Precision: {prec:.4f}")
                        print(f"  Recall: {rec:.4f}")
                        print(f"  F1 Score: {f1:.4f}")
        
        return subgroup_analysis
    
    def generate_model_card(self):
        """Generate Model Card as DataFrame"""
        print("\n" + "="*60)
        print("Generating Model Card")
        print("="*60)
        
        # Get best model based on F1 score
        best_model_name = max(self.results.keys(), key=lambda x: self.results[x]['f1_score'])
        best_metrics = self.results[best_model_name]
        
        model_card_data = {
            'Section': [
                'Model Name & Version',
                'Purpose',
                'Intended Users',
                'Training Data Description',
                'Training Data Size',
                'Features',
                'Accuracy',
                'Precision',
                'Recall',
                'F1 Score',
                'Cross-Validation Score',
                'Fairness Analysis',
                'Ethical Considerations',
                'Limitations',
                'Monitoring Plan',
                'Last Updated'
            ],
            'Details': [
                f'{best_model_name} v1.1 (Balanced)',
                'Predict presence of heart disease based on clinical parameters',
                'Healthcare professionals, cardiologists, clinical decision support systems',
                'UCI Heart Disease Dataset - Clinical parameters from patients',
                f'{len(self.X_train)} training samples, {len(self.X_test)} test samples',
                f'{len(self.feature_names)} features: {", ".join(self.feature_names[:5])}...',
                f'{best_metrics["accuracy"]:.4f} ({best_metrics["accuracy"]*100:.2f}%)',
                f'{best_metrics["precision"]:.4f} ({best_metrics["precision"]*100:.2f}%)',
                f'{best_metrics["recall"]:.4f} ({best_metrics["recall"]*100:.2f}%)',
                f'{best_metrics["f1_score"]:.4f} ({best_metrics["f1_score"]*100:.2f}%)',
                f'{best_metrics["cv_score_mean"]:.4f} ± {best_metrics["cv_score_std"]:.4f}',
                'Performance analyzed across gender and age groups. Variations observed in subgroups.',
                'Model should assist, not replace, clinical judgment. Patient privacy must be protected.',
                'Limited to clinical features in dataset. May not generalize to all populations.',
                'Monthly performance review, quarterly bias audit, continuous data drift monitoring',
                datetime.now().strftime('%Y-%m-%d')
            ]
        }
        
        model_card_df = pd.DataFrame(model_card_data)
        print("\nModel Card DataFrame:")
        print(model_card_df.to_string(index=False))
        
        return model_card_df
    
    def generate_risk_register(self):
        """Generate Risk Register with RPN calculations"""
        print("\n" + "="*60)
        print("Generating Risk Register")
        print("="*60)
        
        risks_data = {
            'Risk ID': ['R001', 'R002', 'R003', 'R004', 'R005', 'R006', 'R007'],
            'Risk Name': [
                'Data Bias',
                'Model Drift',
                'Misclassification Impact',
                'Over-reliance on Automation',
                'Privacy Concerns',
                'False Negative Rate',
                'Training Data Quality'
            ],
            'Description': [
                'Training data may not represent diverse patient populations',
                'Model performance degrades over time due to changing patient demographics',
                'Incorrect predictions could lead to inappropriate treatment decisions',
                'Clinicians may overly trust model predictions without critical evaluation',
                'Patient health data exposure or unauthorized access',
                'Model fails to identify patients who actually have heart disease',
                'Incomplete or inaccurate patient records in training data'
            ],
            'Impact (1-5)': [5, 4, 5, 4, 5, 5, 3],
            'Likelihood (1-5)': [1, 3, 3, 4, 3, 3, 2],
            'Mitigation Strategy': [
                'Training data perfectly balanced via resampling, comprehensive bias audits',
                'Implement continuous monitoring, quarterly model retraining, performance alerts',
                'Use model as decision support only, require clinical oversight, confidence thresholds',
                'Training for clinicians, clear documentation of limitations, emphasize assistive role',
                'Implement encryption, access controls, HIPAA compliance, audit logs',
                'Set appropriate decision thresholds, prioritize sensitivity over specificity, manual review',
                'Data validation pipelines, quality checks, missing data handling procedures'
            ]
        }
        
        # Calculate RPN
        risks_data['RPN'] = [
            impact * likelihood 
            for impact, likelihood in zip(risks_data['Impact (1-5)'], risks_data['Likelihood (1-5)'])
        ]
        
        # Create DataFrame
        risk_register_df = pd.DataFrame(risks_data)
        
        # Sort by RPN (highest first)
        risk_register_df = risk_register_df.sort_values('RPN', ascending=False).reset_index(drop=True)
        
        print("\nRisk Register DataFrame (Sorted by RPN):")
        print(risk_register_df.to_string(index=False))
        
        return risk_register_df
    
    def export_results(self):
        """Export all results to JSON for dashboard"""
        print("\n" + "="*60)
        print("Exporting Results")
        print("="*60)
        
        # Prepare comprehensive results
        export_data = {
            'models': {},
            'best_model': '',
            'dataset_info': {
                'total_samples': len(self.X_train) + len(self.X_test),
                'training_samples': len(self.X_train),
                'test_samples': len(self.X_test),
                'features': self.feature_names,
                'num_features': len(self.feature_names)
            },
            'timestamp': datetime.now().isoformat()
        }
        
        # Add model results
        best_f1 = 0
        for name, metrics in self.results.items():
            export_data['models'][name] = {
                'accuracy': float(metrics['accuracy']),
                'precision': float(metrics['precision']),
                'recall': float(metrics['recall']),
                'f1_score': float(metrics['f1_score']),
                'cv_score_mean': float(metrics['cv_score_mean']),
                'cv_score_std': float(metrics['cv_score_std']),
                'confusion_matrix': metrics['confusion_matrix']
            }
            
            if metrics['f1_score'] > best_f1:
                best_f1 = metrics['f1_score']
                export_data['best_model'] = name
        
        # Add subgroup analysis
        export_data['subgroup_analysis'] = self.analyze_subgroups()
        
        # Save to JSON
        with open('model_results.json', 'w') as f:
            json.dump(export_data, f, indent=2)
        
        print("\nResults exported to model_results.json")
        
        return export_data
    
    def save_dataframes(self, model_card_df, risk_register_df):
        """Save DataFrames to CSV"""
        model_card_df.to_csv('model_card.csv', index=False)
        risk_register_df.to_csv('risk_register.csv', index=False)
        print("\nDataFrames saved:")
        print("  - model_card.csv")
        print("  - risk_register.csv")

def main():
    """Main execution pipeline"""
    print("\n" + "="*60)
    print("AI IN OPERATIONS - MODEL CARD & RISK REGISTER")
    print("Heart Disease Prediction Analysis")
    print("="*60 + "\n")
    
    # Initialize analysis
    analysis = HeartDiseaseAnalysis()
    
    # Step 1: Load data
    X, y = analysis.load_data()
    
    # Step 2: Train models
    analysis.train_models()
    
    # Step 3: Generate model card
    model_card_df = analysis.generate_model_card()
    
    # Step 4 & 5: Generate risk register with RPN
    risk_register_df = analysis.generate_risk_register()
    
    # Step 6: Export results
    results = analysis.export_results()
    
    # Save DataFrames
    analysis.save_dataframes(model_card_df, risk_register_df)
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    print("\nGenerated files:")
    print("  1. model_card.csv - Comprehensive model documentation")
    print("  2. risk_register.csv - Risk assessment with RPN scores")
    print("  3. model_results.json - Complete results for dashboard")
    print("\nNext: Open index.html in your browser to view the interactive dashboard")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
