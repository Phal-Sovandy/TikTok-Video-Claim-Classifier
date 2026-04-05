# TikTok Claim Video Classifier: Classifying Videos using Machine Learning

## Project Overview

This project develops a **machine learning model to classify TikTok videos as either "claims" or "opinions"**, helping identify content that is more likely to violate TikTok's terms of service. The model supports TikTok's content moderation efforts by automatically filtering videos and prioritizing those that require human review.

## Business Context

TikTok receives millions of user reports daily, making it impossible for human moderators to review all flagged videos. Analysis shows that videos containing claims are more likely to violate platform policies than those expressing opinions. This project aims to:

- **Reduce moderation backlog** by automatically classifying videos
- **Prioritize high-risk content** for human review
- **Combat misinformation** on the platform by identifying factual claims
- **Improve moderation efficiency** through intelligent automation

## Project Structure

```
TikTok Video Content Classification/
│
├── tiktok-video-content-classification.ipynb    # Main analysis and modeling notebook
│
├── Data/
│   └── tiktok_dataset.csv                        # Dataset containing video metadata and labels
│
├── Models/                                       # Directory for trained models (optional)
│   └── (trained model files stored here)
│
└── README.md                                     # Project documentation
```

### Directory Details

| Directory                                     | Description                                                                                                             |
| --------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| **Data/**                                     | Contains the TikTok dataset (CSV format) with video transcriptions, engagement metrics, and binary claim/opinion labels |
| **Models/**                                   | Stores serialized trained models for deployment and reuse                                                               |
| **tiktok-video-content-classification.ipynb** | Main Jupyter notebook containing data exploration, feature engineering, model building, evaluation, and conclusions     |

## Dataset Information

### Source

- **Filename**: `tiktok_dataset.csv`
- **Format**: CSV (Comma-Separated Values)
- **Size**: Multiple rows with multi-dimensional features

### Data Dictionary

| Column                     | Description                                                                 | Data Type            |
| -------------------------- | --------------------------------------------------------------------------- | -------------------- |
| `#`                        | Row identifier                                                              | Integer              |
| `claim_status`             | **Target variable**: 'claim' or 'opinion'                                   | Categorical (Binary) |
| `video_id`                 | Unique identifier for each video                                            | String               |
| `video_transcription_text` | Transcribed text content of the video                                       | Text                 |
| `verified_status`          | Whether the author is verified ('verified' or 'not verified')               | Categorical          |
| `view_count`               | Number of views the video received                                          | Integer              |
| `like_count`               | Number of likes the video received                                          | Integer              |
| `share_count`              | Number of shares the video received                                         | Integer              |
| `download_count`           | Number of downloads the video received                                      | Integer              |
| `comment_count`            | Number of comments the video received                                       | Integer              |
| `author_ban_status`        | Ban status of the video author ('banned' or 'under review' or 'not banned') | Categorical          |

### Class Distribution

- **Claims**: ~50.3%
- **Opinions**: ~49.7%
- **Status**: Perfectly balanced dataset (no class imbalance issues)

## Methodology

### 1. Data Exploration & Preprocessing

- Loaded and inspected dataset structure
- Checked for missing values and duplicates
- Analyzed class balance
- Examined text length distribution (Claims average ~13 more characters than opinions)

### 2. Feature Engineering

- **Text Feature Extraction**: Used CountVectorizer with bigrams and trigrams (top 15 features)
- **Numerical Features**: Retained engagement metrics (views, likes, shares, comments, downloads)
- **Categorical Encoding**: One-hot encoded `verified_status` and `author_ban_status`
- **Feature Creation**: Generated `text_length` feature from transcription text

### 3. Data Splitting

- **Training Set**: 60% (used for model training)
- **Validation Set**: 20% (used for hyperparameter tuning)
- **Test Set**: 20% (held out for final evaluation)

### 4. Model Development

#### Model 1: Random Forest Classifier (Champion)

- **Grid Search Parameters**:
  - `max_depth`: [5, 7, None]
  - `max_features`: [0.3, 0.6]
  - `max_samples`: [0.7]
  - `min_samples_leaf`: [1, 2]
  - `min_samples_split`: [2, 3]
  - `n_estimators`: [75, 100, 200]
- **Optimization Metric**: Recall (cross-validation: 5 folds)

#### Model 2: XGBoost Classifier

- **Grid Search Parameters**:
  - `max_depth`: [4, 8, 12]
  - `min_child_weight`: [3, 5]
  - `learning_rate`: [0.01, 0.1]
  - `n_estimators`: [300, 500]
- **Optimization Metric**: Recall
- Note: Slightly outperformed by Random Forest on recall metric

## Results & Performance

### Champion Model: Random Forest Classifier

#### Validation Set Performance

| Metric        | Score |
| ------------- | ----- |
| **Recall**    | 99.5% |
| **Precision** | 99.5% |
| **F1-Score**  | 99.5% |
| **Accuracy**  | 99.5% |

#### Test Set Performance

- Confusion Matrix Results:
  - True Negatives (correct opinions): ~99.5%
  - True Positives (correct claims): ~99.5%
  - False Positives: <0.5%
  - False Negatives: <0.5%

### Top Features (Feature Importance)

The most predictive features for distinguishing claims from opinions:

1. **view_count** - Number of video views
2. **like_count** - Number of likes received
3. **comment_count** - Number of comments
4. **share_count** - Number of shares
5. **download_count** - Number of downloads
6. Text tokenization features (bigrams/trigrams)

**Key Insight**: Engagement metrics are the primary differentiators, suggesting that claim videos generate different audience engagement patterns than opinion videos.

## Installation & Setup

### Prerequisites

- Python 3.7 or higher
- Jupyter Notebook or Jupyter Lab
- pip (Python package manager)

### Installation Steps

1. **Clone or download the project**:

   ```bash
   cd "TikTok Video Content Classification"
   ```

2. **Create a virtual environment** (optional but recommended):

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install required packages**:

   ```bash
   pip install -r requirements.txt
   ```

4. **Launch Jupyter Notebook**:

   ```bash
   jupyter notebook
   ```

5. **Open the notebook**:
   - Open `tiktok-video-content-classification.ipynb` in Jupyter
   - Run cells in order from top to bottom

## Usage

### Running the Complete Analysis

1. Ensure the dataset is in the `Data/` directory
2. Open the Jupyter notebook
3. Run all cells sequentially
4. The notebook will output:
   - Data visualizations
   - Model performance metrics
   - Feature importance analysis
   - Confusion matrices

### Making Predictions on New Data

To apply the trained model to new videos:

```python
# Load the trained model
trained_model = rf_cv.best_estimator_

# Prepare new data (follow same feature engineering)
new_video_features = prepare_features(new_video_data)

# Make predictions
predictions = trained_model.predict(new_video_features)

# Get prediction probabilities
probabilities = trained_model.predict_proba(new_video_features)
```

## Key Findings

✅ **Excellent Model Performance**: Achieved 99.5% recall and precision, effectively identifying claim videos while minimizing false negatives

✅ **Engagement-Driven Classification**: Engagement metrics (views, likes, comments, shares) are the strongest predictors of claim vs. opinion

✅ **Balanced Dataset**: No class imbalance issues, ensuring fair model training

✅ **Practical Deployment Ready**: The model's high recall ensures very few problematic claim videos are missed

## Evaluation Metric Rationale

**Why Recall?**

- False Negatives (claims classified as opinions) are more costly than false positives
- Missing a claim video means a policy-violating video could go unreviewed
- False positives only result in additional human review (acceptable trade-off)
- Maximizing recall ensures the model catches as many claims as possible

## Limitations & Future Improvements

### Current Limitations

- Model performance may degrade if user engagement patterns shift significantly
- Borderline videos mixing claims and opinions remain challenging
- No demographic analysis to ensure fairness across different creator types

### Future Enhancements

1. **Advanced NLP**: Implement embeddings or transformer models for deeper text understanding
2. **Temporal Analysis**: Account for time-based patterns in claim vs. opinion distribution
3. **Fairness Audit**: Analyze model performance across demographic groups
4. **Continuous Learning**: Implement retraining pipeline with new data (quarterly updates)
5. **Explainability**: Add SHAP values for individual prediction explanations
6. **Ensemble Methods**: Combine multiple models for potentially better performance

## Model Deployment Recommendations

1. **Regular Monitoring**: Track model performance on new videos to detect drift
2. **Scheduled Retraining**: Retrain model quarterly with fresh data to maintain performance
3. **A/B Testing**: Validate model effectiveness in production before full rollout
4. **Threshold Optimization**: Adjust decision threshold based on business requirements (precision vs. recall trade-off)
5. **Error Analysis**: Investigate misclassified videos to identify edge cases
6. **Version Control**: Maintain multiple model versions for rollback capability

## Conclusion

This project successfully developed a machine learning solution for TikTok's content moderation challenge. The **Random Forest model achieves near-perfect performance** (99.5% recall/precision) and is ready for deployment. By automatically identifying claim videos, the model will significantly reduce moderator workload while ensuring policy violations are caught effectively.

The model's reliance on engagement metrics provides both accuracy and interpretability—critical for a platform-facing application. With proper monitoring and periodic retraining, this solution can effectively combat misinformation on TikTok while improving operational efficiency.

## Project Timeline

| Phase               | Status     |
| ------------------- | ---------- |
| Data Exploration    | ✓ Complete |
| Feature Engineering | ✓ Complete |
| Model Development   | ✓ Complete |
| Model Evaluation    | ✓ Complete |
| Deployment Ready    | ✓ Complete |

## References

- **Scikit-learn Documentation**: https://scikit-learn.org
- **XGBoost Documentation**: https://xgboost.readthedocs.io
- **Pandas Documentation**: https://pandas.pydata.org

## License

This project is for educational and research purposes.

---

**Last Updated**: April 2026  
**Project Status**: Complete & Production-Ready
