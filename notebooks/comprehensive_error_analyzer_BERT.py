#!/usr/bin/env python3
"""
Comprehensive Error Analysis Dashboard for Sarcasm Detection - BERT Version
Analyzes both false positives and false negatives with interactive visualizations using BERT model
"""

import pandas as pd
import numpy as np
import os
import sys
import torch
from typing import Dict, List, Tuple
from torch.utils.data import DataLoader, TensorDataset
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score
import lime
import lime.lime_text
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
# sys.path.append('../')

# Import the word highlighter
from simple_word_highlighter import SimpleWordHighlighter

class ComprehensiveErrorAnalyzerBERT:
    """Comprehensive error analysis for sarcasm detection using BERT model"""
    
    def __init__(self, min_importance=0.1):
        if torch.backends.mps.is_available():
            device = torch.device("mps")
            print
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
            print("Using CPU")
        self.device = device
        self.min_importance = min_importance
        self.highlighter = SimpleWordHighlighter(min_importance_threshold=min_importance)
        self.model = None
        self.tokenizer = None
        self.explainer = None
        # self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.results = {
            'false_positives': [],
            'false_negatives': [],
            'true_positives': [],
            'true_negatives': []
        }

    def load_and_prepare_data(self, data_path="../datasets/"):
        """Load and prepare sarcasm datasets"""
        from data_loader_utils import load_sarcasm_datasets
        
        print("Loading datasets...")
        sarcastic_df, non_sarcastic_df = load_sarcasm_datasets(data_path)
        
        # Prepare data - Keep emoji separate for display
        sarcastic_df['emoji'] = sarcastic_df['label']
        sarcastic_df['full_text'] = sarcastic_df['text'] + ' ' + sarcastic_df['label']
        non_sarcastic_df['emoji'] = non_sarcastic_df['label']
        non_sarcastic_df['full_text'] = non_sarcastic_df['text'] + ' ' + non_sarcastic_df['label']
        
        sarcastic_df['class'] = 1
        non_sarcastic_df['class'] = 0
        
        # Combine datasets
        df = pd.concat([sarcastic_df, non_sarcastic_df], ignore_index=True)
        
        # Use full dataset for comprehensive analysis
        df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        
        print(f"Dataset prepared: {len(df)} samples")
        return df
    
    def bert_predict_proba(self, texts):
        """BERT prediction function for LIME"""
        if isinstance(texts, str):
            texts = [texts]
        
        # Tokenize
        inputs = self.tokenizer(texts, padding=True, truncation=True, return_tensors='pt')
        inputs = {key: val.to(self.device) for key, val in inputs.items()}
        
        # Predict
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(**inputs)
            probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        return probabilities.cpu().numpy()
    
    def train_and_evaluate(self, df):
        """Train BERT model and get comprehensive evaluation results"""
        print("Training BERT model...")
        
        # Prepare data exactly like BERT notebook
        texts = df['full_text'].tolist()
        labels = df['class'].tolist()
        emojis = df['emoji'].values
        
        # Load pre-trained DistilBERT model and tokenizer
        model_name = 'distilbert-base-uncased'
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        self.model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=2)
        self.model.to(self.device)
        
        # Tokenize and encode the input texts
        inputs = self.tokenizer(texts, padding=True, truncation=True, return_tensors='pt')
        
        # Create TensorDataset
        dataset = TensorDataset(inputs['input_ids'], inputs['attention_mask'], torch.tensor(labels))
        
        # Split dataset - 80/20 as in BERT notebook
        train_size = int(0.8 * len(dataset))
        test_size = len(dataset) - train_size
        train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
        
        # Create data loaders (smaller batch size for faster processing)
        train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        # Define optimizer and training parameters (reduced for demo)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-5)
        epochs = 2  # Reduced for faster processing
        
        # Training loop
        print("Training progress:")
        for epoch in range(epochs):
            self.model.train()
            total_loss = 0
            
            for batch in train_dataloader:
                optimizer.zero_grad()
                
                input_ids, attention_mask, label = [b.to(self.device) for b in batch]
                outputs = self.model(input_ids, attention_mask=attention_mask, labels=label)
                loss = outputs.loss
                total_loss += loss.item()
                
                loss.backward()
                optimizer.step()
            
            avg_loss = total_loss / len(train_dataloader)
            print(f'Epoch {epoch + 1}/{epochs}, Average Training Loss: {avg_loss:.6f}')
        
        # Evaluation on test set
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probas = []
        
        with torch.no_grad():
            for batch in test_dataloader:
                input_ids, attention_mask, label = [b.to(self.device) for b in batch]
                outputs = self.model(input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                probas = torch.nn.functional.softmax(logits, dim=-1)
                preds = torch.argmax(logits, dim=1)
                
                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(label.cpu().tolist())
                all_probas.extend(probas.cpu().tolist())
        
        # Convert to numpy arrays
        y_pred = np.array(all_preds)
        y_test = np.array(all_labels)
        y_proba = np.array(all_probas)
        
        # Get test texts and emojis (reconstruct from test indices)
        test_indices = test_dataset.indices
        X_test = [texts[i] for i in test_indices]
        emojis_test = [emojis[i] for i in test_indices]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        print('\nBERT Results:')
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print("\nConfusion Matrix:")
        print(f"TN: {cm[0,0]:4d}  FP: {cm[0,1]:4d}")
        print(f"FN: {cm[1,0]:4d}  TP: {cm[1,1]:4d}")
        
        # Create LIME explainer
        self.explainer = lime.lime_text.LimeTextExplainer(
            class_names=['Non-Sarcastic', 'Sarcastic']
        )
        
        return X_test, y_test, y_pred, y_proba, cm, emojis_test
    
    def analyze_errors(self, X_test, y_test, y_pred, y_proba, emojis_test=None, num_examples=5):
        """Analyze all types of predictions"""
        
        # Create results dataframe
        results_df = pd.DataFrame({
            'text': X_test,
            'true_label': y_test,
            'predicted_label': y_pred,
            'confidence_non_sarcastic': y_proba[:, 0],
            'confidence_sarcastic': y_proba[:, 1]
        })
        
        if emojis_test is not None:
            results_df['emoji'] = emojis_test
        
        # Categorize predictions
        categories = {
            'false_positives': (results_df['predicted_label'] == 1) & (results_df['true_label'] == 0),
            'false_negatives': (results_df['predicted_label'] == 0) & (results_df['true_label'] == 1),
            'true_positives': (results_df['predicted_label'] == 1) & (results_df['true_label'] == 1),
            'true_negatives': (results_df['predicted_label'] == 0) & (results_df['true_label'] == 0)
        }
        
        # Analyze each category
        for category_name, mask in categories.items():
            category_df = results_df[mask].head(num_examples)
            print(f"\nAnalyzing {category_name}: {len(results_df[mask])} total, showing {len(category_df)}")
            
            for idx, row in category_df.iterrows():
                # Get text for LIME analysis
                text_for_lime = row['text']
                
                # Get LIME explanation using BERT prediction function
                exp = self.explainer.explain_instance(
                    text_for_lime,
                    self.bert_predict_proba,
                    num_features=15,
                    num_samples=500
                )
                
                # Extract word scores
                word_scores = dict(exp.as_list())
                
                # Store result
                result_entry = {
                    'text': row['text'],
                    'true_label': row['true_label'],
                    'predicted_label': row['predicted_label'],
                    'confidence': row['confidence_sarcastic'] if row['predicted_label'] == 1 
                                else row['confidence_non_sarcastic'],
                    'word_scores': word_scores
                }
                
                # Add emoji if available
                if 'emoji' in row:
                    result_entry['emoji'] = row['emoji']
                    # Extract text without emoji for display
                    text_parts = row['text'].rsplit(' ', 1)
                    if len(text_parts) > 1 and text_parts[1] == row['emoji']:
                        result_entry['text_without_emoji'] = text_parts[0]
                    else:
                        result_entry['text_without_emoji'] = row['text']
                
                self.results[category_name].append(result_entry)
        
        return results_df
    
    def analyze_emoji_performance(self, results_df):
        """Analyze model performance for each emoji type"""
        emoji_performance = {}
        
        # Extract emoji from text (last token) if not already present
        if 'emoji' not in results_df.columns:
            results_df['emoji'] = results_df['text'].str.split().str[-1]
        
        print("\n=== EMOJI-SPECIFIC PERFORMANCE ANALYSIS ===")
        print(f"{'Emoji':^8} {'Accuracy':^8} {'Samples':^8} {'FP Rate':^8} {'FN Rate':^8}")
        print("-" * 50)
        
        for emoji in results_df['emoji'].unique():
            emoji_subset = results_df[results_df['emoji'] == emoji]
            
            if len(emoji_subset) > 5:  # Only analyze emojis with sufficient samples
                accuracy = (emoji_subset['predicted_label'] == emoji_subset['true_label']).mean()
                
                # Count error types
                fp_count = len(emoji_subset[(emoji_subset['predicted_label'] == 1) & (emoji_subset['true_label'] == 0)])
                fn_count = len(emoji_subset[(emoji_subset['predicted_label'] == 0) & (emoji_subset['true_label'] == 1)])
                tp_count = len(emoji_subset[(emoji_subset['predicted_label'] == 1) & (emoji_subset['true_label'] == 1)])
                tn_count = len(emoji_subset[(emoji_subset['predicted_label'] == 0) & (emoji_subset['true_label'] == 0)])
                total_count = len(emoji_subset)
                
                emoji_performance[emoji] = {
                    'accuracy': accuracy,
                    'total_samples': total_count,
                    'false_positives': fp_count,
                    'false_negatives': fn_count,
                    'true_positives': tp_count,
                    'true_negatives': tn_count,
                    'fp_rate': fp_count / total_count,
                    'fn_rate': fn_count / total_count,
                    'precision': tp_count / (tp_count + fp_count) if (tp_count + fp_count) > 0 else 0,
                    'recall': tp_count / (tp_count + fn_count) if (tp_count + fn_count) > 0 else 0
                }
                
                # Display results
                print(f"{emoji:^8} {accuracy:^8.3f} {total_count:^8d} {emoji_performance[emoji]['fp_rate']:^8.3f} {emoji_performance[emoji]['fn_rate']:^8.3f}")
        
        # Sort by accuracy and return
        emoji_performance_sorted = dict(sorted(emoji_performance.items(), key=lambda x: x[1]['accuracy'], reverse=True))
        
        print(f"\n📊 Best performing emojis (accuracy):")
        for emoji, perf in list(emoji_performance_sorted.items())[:5]:
            print(f"  {emoji}: {perf['accuracy']:.3f} accuracy ({perf['total_samples']} samples)")
        
        print(f"\n⚠️ Most problematic emojis (accuracy):")
        for emoji, perf in list(emoji_performance_sorted.items())[-5:]:
            print(f"  {emoji}: {perf['accuracy']:.3f} accuracy ({perf['total_samples']} samples)")
        
        return emoji_performance_sorted
    
    def generate_comprehensive_dashboard(self, cm, output_file="comprehensive_error_analysis_BERT.html"):
        """Generate comprehensive HTML dashboard"""
        
        print(f"\nGenerating BERT dashboard with {sum(len(v) for v in self.results.values())} analyzed examples...")
        
        html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Comprehensive Sarcasm Detection Error Analysis - BERT Model</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }}
        
        .dashboard {{
            max-width: 1400px;
            margin: 0 auto;
        }}
        
        .header {{
            background: white;
            border-radius: 20px;
            padding: 40px;
            margin-bottom: 30px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.1);
            text-align: center;
        }}
        
        .header h1 {{
            color: #333;
            font-size: 2.5em;
            margin-bottom: 10px;
        }}
        
        .header p {{
            color: #666;
            font-size: 1.2em;
        }}
        
        .model-badge {{
            background: linear-gradient(135deg, #ff6b6b, #ee5a24);
            color: white;
            padding: 8px 16px;
            border-radius: 20px;
            font-weight: bold;
            margin: 10px 0;
            display: inline-block;
        }}
        
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        
        .metric-card {{
            background: white;
            border-radius: 15px;
            padding: 25px;
            box-shadow: 0 5px 20px rgba(0,0,0,0.1);
            transition: transform 0.3s;
        }}
        
        .metric-card:hover {{
            transform: translateY(-5px);
        }}
        
        .metric-value {{
            font-size: 3em;
            font-weight: bold;
            margin-bottom: 10px;
        }}
        
        .metric-label {{
            color: #666;
            font-size: 1.1em;
        }}
        
        .metric-card.accuracy {{ border-top: 4px solid #4CAF50; }}
        .metric-card.accuracy .metric-value {{ color: #4CAF50; }}
        
        .metric-card.fp {{ border-top: 4px solid #FF9800; }}
        .metric-card.fp .metric-value {{ color: #FF9800; }}
        
        .metric-card.fn {{ border-top: 4px solid #f44336; }}
        .metric-card.fn .metric-value {{ color: #f44336; }}
        
        .metric-card.tp {{ border-top: 4px solid #2196F3; }}
        .metric-card.tp .metric-value {{ color: #2196F3; }}
        
        .tabs {{
            background: white;
            border-radius: 15px;
            padding: 10px;
            margin-bottom: 20px;
            box-shadow: 0 3px 15px rgba(0,0,0,0.1);
        }}
        
        .tab-buttons {{
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
        }}
        
        .tab-button {{
            padding: 12px 24px;
            border: none;
            background: #f0f0f0;
            border-radius: 10px;
            cursor: pointer;
            font-size: 1em;
            font-weight: 500;
            transition: all 0.3s;
        }}
        
        .tab-button:hover {{
            background: #e0e0e0;
        }}
        
        .tab-button.active {{
            background: linear-gradient(135deg, #667eea, #764ba2);
            color: white;
        }}
        
        .tab-content {{
            display: none;
        }}
        
        .tab-content.active {{
            display: block;
        }}
        
        .examples-container {{
            background: white;
            border-radius: 15px;
            padding: 30px;
            box-shadow: 0 5px 20px rgba(0,0,0,0.1);
        }}
        
        .example-card {{
            background: #f8f9fa;
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 20px;
            border-left: 4px solid #667eea;
        }}
        
        .example-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 15px;
        }}
        
        .example-number {{
            background: linear-gradient(135deg, #667eea, #764ba2);
            color: white;
            padding: 5px 15px;
            border-radius: 20px;
            font-weight: bold;
        }}
        
        .confidence-badge {{
            padding: 5px 15px;
            border-radius: 20px;
            color: white;
            font-weight: 500;
        }}
        
        .high-confidence {{ background: #4CAF50; }}
        .medium-confidence {{ background: #FF9800; }}
        .low-confidence {{ background: #f44336; }}
        
        .text-content {{
            background: white;
            padding: 15px;
            border-radius: 8px;
            margin: 15px 0;
            font-size: 1.1em;
            line-height: 1.6;
        }}
        
        .word-analysis {{
            margin-top: 20px;
        }}
        
        .word-chips {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 10px;
        }}
        
        .word-chip {{
            padding: 6px 12px;
            border-radius: 20px;
            font-size: 0.9em;
            font-weight: 500;
            transition: transform 0.2s;
        }}
        
        .word-chip:hover {{
            transform: scale(1.05);
        }}
        
        .word-positive {{
            background: #ffebee;
            color: #c62828;
            border: 1px solid #ef5350;
        }}
        
        .word-negative {{
            background: #e3f2fd;
            color: #1565c0;
            border: 1px solid #42a5f5;
        }}
        
        .confusion-matrix {{
            background: white;
            border-radius: 15px;
            padding: 30px;
            margin-bottom: 30px;
            box-shadow: 0 5px 20px rgba(0,0,0,0.1);
        }}
        
        .matrix-table {{
            width: 100%;
            max-width: 500px;
            margin: 20px auto;
            border-collapse: collapse;
        }}
        
        .matrix-table th, .matrix-table td {{
            padding: 15px;
            text-align: center;
            border: 1px solid #e0e0e0;
        }}
        
        .matrix-table th {{
            background: #f5f5f5;
            font-weight: 600;
        }}
        
        .matrix-cell {{
            font-size: 1.5em;
            font-weight: bold;
        }}
        
        .cell-tn {{ color: #4CAF50; }}
        .cell-fp {{ color: #FF9800; }}
        .cell-fn {{ color: #f44336; }}
        .cell-tp {{ color: #2196F3; }}
        
        .insights-section {{
            background: #fff3e0;
            border-left: 4px solid #ff9800;
            padding: 20px;
            border-radius: 8px;
            margin-top: 20px;
        }}
        
        .insights-section h3 {{
            color: #e65100;
            margin-bottom: 10px;
        }}
        
        .insights-list {{
            list-style: none;
            padding-left: 0;
        }}
        
        .insights-list li {{
            padding: 5px 0;
            color: #666;
        }}
        
        .insights-list li:before {{
            content: "→ ";
            color: #ff9800;
            font-weight: bold;
            margin-right: 5px;
        }}
    </style>
</head>
<body>
    <div class="dashboard">
        <div class="header">
            <h1>🔍 Comprehensive Sarcasm Detection Analysis</h1>
            <div class="model-badge">🤖 DistilBERT Model</div>
            <p>Deep Dive into BERT Model Performance and Error Patterns</p>
        </div>
        
        <!-- Metrics Grid -->
        <div class="metrics-grid">
            <div class="metric-card accuracy">
                <div class="metric-value">{(cm[0,0] + cm[1,1]) / cm.sum() * 100:.1f}%</div>
                <div class="metric-label">Overall Accuracy</div>
            </div>
            <div class="metric-card fp">
                <div class="metric-value">{cm[0,1]}</div>
                <div class="metric-label">False Positives</div>
            </div>
            <div class="metric-card fn">
                <div class="metric-value">{cm[1,0]}</div>
                <div class="metric-label">False Negatives</div>
            </div>
            <div class="metric-card tp">
                <div class="metric-value">{cm[1,1]}</div>
                <div class="metric-label">True Positives</div>
            </div>
        </div>
        
        <!-- Confusion Matrix -->
        <div class="confusion-matrix">
            <h2>Confusion Matrix - BERT Model</h2>
            <table class="matrix-table">
                <thead>
                    <tr>
                        <th></th>
                        <th>Predicted<br>Non-Sarcastic</th>
                        <th>Predicted<br>Sarcastic</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <th>Actual<br>Non-Sarcastic</th>
                        <td class="matrix-cell cell-tn">{cm[0,0]}</td>
                        <td class="matrix-cell cell-fp">{cm[0,1]}</td>
                    </tr>
                    <tr>
                        <th>Actual<br>Sarcastic</th>
                        <td class="matrix-cell cell-fn">{cm[1,0]}</td>
                        <td class="matrix-cell cell-tp">{cm[1,1]}</td>
                    </tr>
                </tbody>
            </table>
        </div>
        
        <!-- Tabs -->
        <div class="tabs">
            <div class="tab-buttons">
                <button class="tab-button active" onclick="showTab('fp')">
                    False Positives ({len(self.results['false_positives'])})
                </button>
                <button class="tab-button" onclick="showTab('fn')">
                    False Negatives ({len(self.results['false_negatives'])})
                </button>
                <button class="tab-button" onclick="showTab('tp')">
                    True Positives ({len(self.results['true_positives'])})
                </button>
                <button class="tab-button" onclick="showTab('tn')">
                    True Negatives ({len(self.results['true_negatives'])})
                </button>
            </div>
        </div>
        
        <!-- Tab Contents -->
        <div id="fp" class="tab-content active">
            <div class="examples-container">
                <h2>False Positives - Non-Sarcastic Misclassified as Sarcastic (BERT)</h2>
                {self._generate_examples_html(self.results['false_positives'], 'False Positive')}
                
                <div class="insights-section">
                    <h3>💡 BERT Model - False Positive Patterns</h3>
                    <ul class="insights-list">
                        <li>BERT may misinterpret contextual embeddings of positive words in non-sarcastic contexts</li>
                        <li>Complex attention patterns might focus on misleading word combinations</li>
                        <li>Pre-trained knowledge may bias toward sarcastic interpretations of certain phrases</li>
                    </ul>
                </div>
            </div>
        </div>
        
        <div id="fn" class="tab-content">
            <div class="examples-container">
                <h2>False Negatives - Sarcastic Misclassified as Non-Sarcastic (BERT)</h2>
                {self._generate_examples_html(self.results['false_negatives'], 'False Negative')}
                
                <div class="insights-section">
                    <h3>💡 BERT Model - False Negative Patterns</h3>
                    <ul class="insights-list">
                        <li>Subtle sarcasm may not activate the correct attention mechanisms</li>
                        <li>Complex irony patterns might be beyond BERT's contextual understanding</li>
                        <li>Domain-specific sarcasm may not align with BERT's pre-training data</li>
                    </ul>
                </div>
            </div>
        </div>
        
        <div id="tp" class="tab-content">
            <div class="examples-container">
                <h2>True Positives - Correctly Identified Sarcasm (BERT)</h2>
                {self._generate_examples_html(self.results['true_positives'], 'True Positive')}
                
                <div class="insights-section">
                    <h3>✅ BERT Model Strengths</h3>
                    <ul class="insights-list">
                        <li>Strong contextual understanding of sarcastic patterns</li>
                        <li>Effective attention mechanisms for detecting contradictory sentiment</li>
                        <li>Good performance on common sarcastic expressions learned during pre-training</li>
                    </ul>
                </div>
            </div>
        </div>
        
        <div id="tn" class="tab-content">
            <div class="examples-container">
                <h2>True Negatives - Correctly Identified Non-Sarcasm (BERT)</h2>
                {self._generate_examples_html(self.results['true_negatives'], 'True Negative')}
                
                <div class="insights-section">
                    <h3>✅ BERT Non-Sarcasm Detection</h3>
                    <ul class="insights-list">
                        <li>Excellent at recognizing genuine sentiment through contextual embeddings</li>
                        <li>Strong performance on straightforward, factual statements</li>
                        <li>Effective use of attention mechanisms to avoid false sarcasm detection</li>
                    </ul>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        function showTab(tabName) {{
            // Hide all tabs
            const tabs = document.querySelectorAll('.tab-content');
            tabs.forEach(tab => tab.classList.remove('active'));
            
            // Remove active from all buttons
            const buttons = document.querySelectorAll('.tab-button');
            buttons.forEach(button => button.classList.remove('active'));
            
            // Show selected tab
            document.getElementById(tabName).classList.add('active');
            
            // Mark button as active
            event.target.classList.add('active');
        }}
    </script>
</body>
</html>
"""
        
        # Save file
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"✅ BERT Dashboard saved to: {output_file}")
        return output_file
    
    def _generate_examples_html(self, examples, category_name):
        """Generate HTML for a list of examples"""
        html_parts = []
        
        for i, example in enumerate(examples):
            # Determine confidence level
            conf = example['confidence']
            conf_class = 'high-confidence' if conf > 0.8 else 'medium-confidence' if conf > 0.6 else 'low-confidence'
            
            # Get word importance
            word_scores = example['word_scores']
            positive_words = [(w, s) for w, s in word_scores.items() if s > 0]
            negative_words = [(w, abs(s)) for w, s in word_scores.items() if s < 0]
            
            positive_words.sort(key=lambda x: x[1], reverse=True)
            negative_words.sort(key=lambda x: x[1], reverse=True)
            
            # Get text and emoji for display
            full_text = example['text']  # Full text with emoji
            emoji = example.get('emoji', '')
            
            # Create highlighted text using full text (so emoji is included in highlighting)
            highlighted = self.highlighter.highlight_text(
                full_text, 
                word_scores, 
                "sarcastic"
            )
            
            html_parts.append(f"""
                <div class="example-card">
                    <div class="example-header">
                        <span class="example-number">{category_name} #{i+1}</span>
                        {f'<span style="font-size: 1.5em; margin: 0 10px;">Emoji: {emoji}</span>' if emoji else ''}
                        <span class="confidence-badge {conf_class}">
                            Confidence: {conf:.1%}
                        </span>
                    </div>
                    
                    <div class="text-content">
                        <strong>Original text:</strong> {full_text[:500]}{'...' if len(full_text) > 500 else ''}
                    </div>
                    
                    {highlighted}
                    
                    <div class="word-analysis">
                        <h4>BERT + LIME Word Importance Analysis</h4>
                        
                        <div style="margin-bottom: 15px;">
                            <strong>Words indicating SARCASM:</strong>
                            <div class="word-chips">
                                {' '.join([f'<span class="word-chip word-positive">{w} ({s:.2f})</span>' 
                                          for w, s in positive_words[:8]])}
                            </div>
                        </div>
                        
                        <div>
                            <strong>Words indicating NON-SARCASM:</strong>
                            <div class="word-chips">
                                {' '.join([f'<span class="word-chip word-negative">{w} (-{s:.2f})</span>' 
                                          for w, s in negative_words[:8]])}
                            </div>
                        </div>
                    </div>
                </div>
            """)
        
        return '\n'.join(html_parts)

def main():
    """Main execution"""
    print("=" * 60)
    print("COMPREHENSIVE ERROR ANALYSIS FOR SARCASM DETECTION - BERT MODEL")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = ComprehensiveErrorAnalyzerBERT(min_importance=0.05)
    
    # Load data
    df = analyzer.load_and_prepare_data()
    
    # Train and evaluate
    X_test, y_test, y_pred, y_proba, cm, emojis_test = analyzer.train_and_evaluate(df)
    
    # Analyze errors
    results_df = analyzer.analyze_errors(X_test, y_test, y_pred, y_proba, emojis_test, num_examples=500)
    results_df.to_csv("../results/comprehensive_error_analysis_BERT_results.csv", index=False)

    # Analyze emoji-specific performance
    emoji_performance = analyzer.analyze_emoji_performance(results_df)
    # Generate dashboard
    output_file = analyzer.generate_comprehensive_dashboard(
        cm, 
        output_file="../results/comprehensive_error_analysis_BERT.html"
    )
    
    print("\n" + "=" * 60)
    print("✨ BERT ANALYSIS COMPLETE!")
    print(f"📊 Dashboard generated: {os.path.abspath(output_file)}")
    print("=" * 60)
    
    return output_file

if __name__ == "__main__":
    output_path = main()