# Sarcasm and Emoji Detection in Social Media Text

## 🚀 Quick Start - Running the BERT Error Analysis

### Prerequisites
```bash
# Install required packages
pip install torch transformers pandas numpy scikit-learn lime
```

### Running the Comprehensive Error Analysis

1. **Navigate to notebooks directory**:
```bash
cd notebooks/
```

2. **Run the BERT error analyzer**:
```bash
python comprehensive_error_analyzer_BERT.py
```

This will:
- Load ~40,000 tweets with emojis (20K sarcastic, 20K non-sarcastic)
- Train a DistilBERT model for sarcasm classification
- Generate comprehensive error analysis including:
  - False positives/negatives analysis with LIME explanations
  - Per-emoji performance metrics (accuracy, FP/FN rates)
  - Interactive HTML dashboard with visualizations
  - Word importance scores for each prediction

3. **View results**:
- **HTML Dashboard**: `results/comprehensive_error_analysis_BERT.html`
- **CSV Results**: `results/comprehensive_error_analysis_BERT_results.csv`
- **Console Output**: Emoji-specific accuracy metrics

### Output Example
```
=== EMOJI-SPECIFIC PERFORMANCE ANALYSIS ===
 Emoji   Accuracy  Samples  FP Rate  FN Rate
--------------------------------------------------
   🤔      0.875      320     0.050    0.075
   😡      0.857      298     0.071    0.072
   👌      0.806      305     0.097    0.097
   😂      0.638      412     0.181    0.181
   
📊 Best performing emojis (accuracy):
  🤔: 0.875 accuracy (320 samples)
  😡: 0.857 accuracy (298 samples)

⚠️ Most problematic emojis (accuracy):
  😂: 0.638 accuracy (412 samples)
  😑: 0.605 accuracy (385 samples)
```

## Abstract

This repository contains machine learning models and datasets for two related natural language processing tasks: (1) sarcasm detection in social media text and (2) emoji prediction/classification from textual content. The research investigates the role of emojis in conveying sarcastic intent and develops computational models to automatically detect both sarcasm and predict appropriate emojis in social media communications.

## Research Overview

### Motivation

Sarcasm detection is a challenging task in natural language processing due to the inherent ambiguity and context-dependency of sarcastic expressions. Emojis have become integral to digital communication, often serving as emotional and contextual markers that can indicate sarcastic intent. This research explores the bidirectional relationship between sarcasm and emoji usage in social media text.

### Research Questions

1. **Sarcasm Detection**: Can machine learning models effectively detect sarcastic intent in social media posts?
2. **Emoji Prediction**: How accurately can models predict the appropriate emoji based on textual content?
3. **Emoji-Sarcasm Relationship**: What role do emojis play in indicating sarcastic intent, and how does their presence affect sarcasm detection accuracy?

## Datasets

### Primary Datasets

#### Sarcasm Detection Datasets
- **`sarc_emojis_1000.csv`**: Curated dataset of 20,000 sarcastic tweets (1,000 examples per emoji for the 20 most frequent emojis in sarcastic contexts)
- **`not_sarc_emojis_1000.csv`**: Balanced dataset of 20,000 non-sarcastic tweets with the same emoji distribution
- **`sarcastic_tweets.csv`**: Large-scale dataset of sarcastic social media posts
- **`not_sarcastic_tweets.txt`**: Corresponding non-sarcastic examples for balanced training

#### Raw Data Sources
- **`twittes.json`** & **`twittes_not.json`**: Original Twitter data collections
- **Reddit data**: Used for additional sarcasm detection training (`trained_balanced_sarcasm`)
- **Sentiment140**: Twitter sentiment dataset for baseline comparisons

### Data Characteristics

The datasets focus on the 20 most frequently occurring emojis in sarcastic contexts:
`😐`, `👏`, `😏`, `😊`, `😁`, `🤔`, `😡`, `👍`, `😳`, `😑`, `😄`, `👌`, `😃`, `☺`, `😔`, `😜`, `😂`, `😒`, `🙄`, `😉`

Each emoji category contains balanced examples of sarcastic and non-sarcastic usage, enabling controlled experiments on the relationship between emoji usage and sarcastic intent.

## Methodology

### Machine Learning Approaches

#### Traditional Machine Learning
- **Support Vector Machines (SVM)**: Implemented with various feature extraction techniques
  - Unigrams
  - Character n-grams (2-gram and 3-gram)
  - Word n-grams (2-gram)
- **Random Forest**: Ensemble method with same feature variations
- **Logistic Regression**: Linear baseline model

#### Deep Learning Approaches
- **BERT (Bidirectional Encoder Representations from Transformers)**
  - DistilBERT for computational efficiency
  - Fine-tuned for both sarcasm detection and emoji classification
- **RoBERTa**: Robustly optimized BERT approach
- **Twitter-specific models**: Pre-trained models adapted for social media text

### Experimental Design

#### Sarcasm Detection Experiments
1. **Text-only models**: Sarcasm detection without emoji information
2. **Emoji-inclusive models**: Sarcasm detection with emoji features
3. **Emoji contribution analysis**: Measuring the impact of emoji presence on model performance

#### Emoji Prediction Experiments
1. **Multi-class classification**: Predicting one of 20 emoji categories from text
2. **Feature analysis**: Identifying textual patterns associated with specific emojis
3. **Cross-validation**: Ensuring robust performance across different text types

## Results

### Sarcasm Detection Performance

| Model | Feature Type | Accuracy | Precision | Recall | F1-Score |
|-------|-------------|----------|-----------|--------|----------|
| Logistic Regression | Character 3-grams | 0.7416 | 0.7413 | 0.7423 | 0.7418 |
| SVM | Unigrams | 0.7225 | 0.7226 | 0.7223 | 0.7224 |
| SVM | Character 3-grams | 0.7279 | 0.7290 | 0.7255 | 0.7272 |
| Random Forest | Character 3-grams | 0.7361 | 0.7549 | 0.6993 | 0.7260 |
| BERT | Full text + emojis | 0.7275 | 0.8163 | 0.5819 | 0.6794 |

### Emoji Prediction Performance

The BERT-based emoji classification model achieved an overall accuracy of **17.6%** on the 20-class emoji prediction task, with significant variation across emoji categories. Performance analysis revealed:

- **High-performing emojis**: 🤔 (87.5% accuracy), 😡 (85.7% accuracy), 👌 (80.6% accuracy)
- **Challenging emojis**: 😑 (60.5% accuracy), 😂 (63.8% accuracy), 😔 (65.7% accuracy)

### Key Findings

1. **Emoji Impact on Sarcasm Detection**: Including emoji information in sarcasm detection models showed marginal improvement, suggesting that textual context remains the primary indicator of sarcastic intent.

2. **Emoji-Specific Patterns**: Certain emojis (🤔, 😡, 👌) showed more consistent usage patterns, leading to higher classification accuracy.

3. **Model Performance**: Traditional machine learning approaches with carefully engineered features (particularly character 3-grams) performed competitively with transformer-based models for sarcasm detection.

4. **False Positive/Negative Analysis**: Detailed error analysis revealed common misclassification patterns, particularly for ambiguous emojis like 😊 and 😂 that can be used both sarcastically and genuinely.

## Repository Structure

```
├── datasets/                     # Curated datasets
│   ├── sarc_emojis_1000.csv     # Sarcastic tweets with emojis
│   ├── not_sarc_emojis_1000.csv # Non-sarcastic tweets with emojis
│   └── ...                      # Additional raw datasets
├── notebooks/                    # Jupyter notebooks with experiments
│   ├── sarcasm-detection/       # Sarcasm detection experiments
│   │   ├── final_sarcasm_detection_SVM_RF_LR_BERT.ipynb
│   │   └── emoji_contribution_for_sarcasm_detection_BERT.ipynb
│   ├── emojis-detection/        # Emoji prediction experiments
│   │   ├── BERT_final.ipynb
│   │   ├── random_forest_*.ipynb
│   │   └── svm_*.ipynb
│   └── results_and_run_model.ipynb # Model evaluation and deployment
└── README_he.md                  # Hebrew documentation
```

## Technical Implementation

### Data Preprocessing
- Text normalization and cleaning
- Emoji standardization and encoding
- Balanced sampling strategies for class imbalance
- Train/validation/test splits with stratification by emoji type

### Feature Engineering
- **N-gram features**: Character and word-level n-grams
- **Embedding representations**: BERT and RoBERTa contextual embeddings
- **Emoji encoding**: One-hot encoding and embedding approaches
- **Hybrid features**: Combining textual and emoji information

### Model Training
- **Cross-validation**: Stratified k-fold validation
- **Hyperparameter optimization**: Grid search for traditional models
- **Fine-tuning**: Transformer model adaptation with appropriate learning rates
- **Regularization**: Dropout and weight decay for generalization

## Applications and Future Work

### Potential Applications
1. **Social Media Monitoring**: Automated detection of sarcastic content for brand monitoring
2. **Sentiment Analysis Enhancement**: Improving sentiment classification by accounting for sarcasm
3. **Content Moderation**: Identifying potentially problematic sarcastic content
4. **Human-Computer Interaction**: Better understanding of user intent in conversational AI

### Future Research Directions
1. **Multimodal Analysis**: Incorporating visual content (memes, images) with text and emojis
2. **Cross-lingual Studies**: Extending the approach to other languages and cultures
3. **Temporal Analysis**: Studying how emoji-sarcasm relationships evolve over time
4. **Context-Aware Models**: Incorporating conversation context and user history
5. **Explainable AI**: Developing interpretable models to understand sarcasm indicators

## Experimental Reproducibility

### Requirements
- Python 3.7+
- scikit-learn 1.0+
- transformers 4.20+
- pandas, numpy, matplotlib
- torch (for BERT/RoBERTa models)

### Running Experiments
1. **Data Setup**: Download datasets from provided Google Drive links
2. **Environment**: Install requirements from notebooks
3. **Execution**: Run notebooks in sequence:
   - Start with data preprocessing (`prep_data.ipynb`)
   - Execute model training notebooks by category
   - Evaluate results using `results_and_run_model.ipynb`

## Citation

If you use this work in your research, please cite:

```
@misc{sarcasm-emoji-detection-2023,
  title={Sarcasm and Emoji Detection in Social Media Text: A Machine Learning Approach},
  author={JCT NLP Lab},
  year={2023},
  publisher={GitHub},
  url={https://github.com/jct-nlp/sarcasm-emojis}
}
```

## Acknowledgments

This research was conducted as part of natural language processing studies, focusing on the computational understanding of sarcasm and emoji usage in digital communication. The datasets include carefully curated social media content, and all experiments follow ethical guidelines for social media research.

## Contact

For questions about the research methodology, datasets, or implementation details, please open an issue in this repository.