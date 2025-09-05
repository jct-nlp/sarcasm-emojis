#!/usr/bin/env python3
"""
Comprehensive Error Analysis Dashboard for Sarcasm Detection
Analyzes both false positives and false negatives with interactive visualizations
"""

import pandas as pd
import numpy as np
import os
import sys
from typing import Dict, List, Tuple
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
import lime
import lime.lime_text
import json
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.append('../')

# Import the word highlighter
from simple_word_highlighter import SimpleWordHighlighter

class ComprehensiveErrorAnalyzer:
    """Comprehensive error analysis for sarcasm detection models"""
    
    def __init__(self, min_importance=0.1):
        self.min_importance = min_importance
        self.highlighter = SimpleWordHighlighter(min_importance_threshold=min_importance)
        self.pipeline = None
        self.explainer = None
        self.results = {
            'false_positives': [],
            'false_negatives': [],
            'true_positives': [],
            'true_negatives': []
        }
        
    def load_and_prepare_data(self, data_path="./datasets/"):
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
        
        # Sample for faster processing
        sample_size = 5000
        if len(sarcastic_df) > sample_size:
            sarcastic_df = sarcastic_df.sample(n=sample_size, random_state=42)
        if len(non_sarcastic_df) > sample_size:
            non_sarcastic_df = non_sarcastic_df.sample(n=sample_size, random_state=42)
        
        # Combine datasets
        df = pd.concat([sarcastic_df, non_sarcastic_df], ignore_index=True)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        print(f"Dataset prepared: {len(df)} samples")
        return df
    
    def train_and_evaluate(self, df):
        """Train model and get comprehensive evaluation results"""
        print("Training model...")
        
        # Prepare data
        X = df['full_text'].values
        y = df['class'].values
        emojis = df['emoji'].values if 'emoji' in df.columns else None
        
        # Split data
        if emojis is not None:
            X_train, X_test, y_train, y_test, emojis_train, emojis_test = train_test_split(
                X, y, emojis, test_size=0.25, random_state=42, stratify=y
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.25, random_state=42, stratify=y
            )
            emojis_test = None
        
        # Create pipeline
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=3000, ngram_range=(1, 2))),
            ('classifier', LogisticRegression(random_state=42, max_iter=1000, C=1.0))
        ])
        
        # Train model
        self.pipeline.fit(X_train, y_train)
        
        # Get predictions
        y_pred = self.pipeline.predict(X_test)
        y_proba = self.pipeline.predict_proba(X_test)
        
        # Create LIME explainer
        self.explainer = lime.lime_text.LimeTextExplainer(
            class_names=['Non-Sarcastic', 'Sarcastic']
        )
        
        # Calculate metrics
        accuracy = (y_pred == y_test).mean()
        cm = confusion_matrix(y_test, y_pred)
        
        print(f"Model accuracy: {accuracy:.3f}")
        print("\nConfusion Matrix:")
        print(f"TN: {cm[0,0]:4d}  FP: {cm[0,1]:4d}")
        print(f"FN: {cm[1,0]:4d}  TP: {cm[1,1]:4d}")
        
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
                # Get text for LIME analysis (use original full text for model prediction)
                text_for_lime = row['text']
                
                # Get LIME explanation
                exp = self.explainer.explain_instance(
                    text_for_lime,
                    self.pipeline.predict_proba,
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
    
    def generate_comprehensive_dashboard(self, cm, output_file="comprehensive_error_analysis.html"):
        """Generate comprehensive HTML dashboard"""
        
        print(f"\nGenerating dashboard with {sum(len(v) for v in self.results.values())} analyzed examples...")
        
        html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Comprehensive Sarcasm Detection Error Analysis</title>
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
            <p>Deep Dive into Model Performance and Error Patterns</p>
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
            <h2>Confusion Matrix</h2>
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
                <h2>False Positives - Non-Sarcastic Misclassified as Sarcastic</h2>
                {self._generate_examples_html(self.results['false_positives'], 'False Positive')}
                
                <div class="insights-section">
                    <h3>💡 Key Insights for False Positives</h3>
                    <ul class="insights-list">
                        <li>Model tends to misinterpret certain positive words in non-sarcastic contexts</li>
                        <li>Exclamation marks and emphatic language can trigger false sarcasm detection</li>
                        <li>Context-dependent phrases need better contextual understanding</li>
                    </ul>
                </div>
            </div>
        </div>
        
        <div id="fn" class="tab-content">
            <div class="examples-container">
                <h2>False Negatives - Sarcastic Misclassified as Non-Sarcastic</h2>
                {self._generate_examples_html(self.results['false_negatives'], 'False Negative')}
                
                <div class="insights-section">
                    <h3>💡 Key Insights for False Negatives</h3>
                    <ul class="insights-list">
                        <li>Subtle sarcasm without obvious markers is often missed</li>
                        <li>Complex irony requiring world knowledge is challenging</li>
                        <li>Deadpan or understated sarcasm needs improved detection</li>
                    </ul>
                </div>
            </div>
        </div>
        
        <div id="tp" class="tab-content">
            <div class="examples-container">
                <h2>True Positives - Correctly Identified Sarcasm</h2>
                {self._generate_examples_html(self.results['true_positives'], 'True Positive')}
                
                <div class="insights-section">
                    <h3>✅ What Works Well</h3>
                    <ul class="insights-list">
                        <li>Clear sarcastic markers like "Oh great" or "wonderful" are well detected</li>
                        <li>Contradictory sentiment patterns are successfully identified</li>
                        <li>Common sarcastic phrases are reliably recognized</li>
                    </ul>
                </div>
            </div>
        </div>
        
        <div id="tn" class="tab-content">
            <div class="examples-container">
                <h2>True Negatives - Correctly Identified Non-Sarcasm</h2>
                {self._generate_examples_html(self.results['true_negatives'], 'True Negative')}
                
                <div class="insights-section">
                    <h3>✅ Reliable Non-Sarcasm Detection</h3>
                    <ul class="insights-list">
                        <li>Straightforward statements are correctly classified</li>
                        <li>Genuine positive sentiment is well distinguished</li>
                        <li>Factual content without irony is properly identified</li>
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
        
        print(f"✅ Dashboard saved to: {output_file}")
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
            display_text = example.get('text_without_emoji', example['text'])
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
                        <h4>Word Importance Analysis</h4>
                        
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
    
    def _get_emoji_insights(self, examples, error_type):
        """Generate emoji-specific insights"""
        if not examples:
            return ""
        
        # Count emojis in examples
        emoji_counts = {}
        for example in examples:
            emoji = example.get('emoji', '')
            if emoji:
                emoji_counts[emoji] = emoji_counts.get(emoji, 0) + 1
        
        if not emoji_counts:
            return ""
        
        # Generate insights based on most common problematic emojis
        insights = []
        sorted_emojis = sorted(emoji_counts.items(), key=lambda x: x[1], reverse=True)
        
        if error_type == 'false_positive':
            for emoji, count in sorted_emojis[:3]:
                insights.append(f"<li>Emoji '{emoji}' appears in {count} false positives - may be misleading the model</li>")
        elif error_type == 'false_negative':
            for emoji, count in sorted_emojis[:3]:
                insights.append(f"<li>Sarcastic texts with emoji '{emoji}' ({count} cases) are often missed by the model</li>")
        
        return '\n'.join(insights)

def main():
    """Main execution"""
    print("=" * 60)
    print("COMPREHENSIVE ERROR ANALYSIS FOR SARCASM DETECTION")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = ComprehensiveErrorAnalyzer(min_importance=0.05)
    
    # Load data
    df = analyzer.load_and_prepare_data()
    
    # Train and evaluate
    X_test, y_test, y_pred, y_proba, cm, emojis_test = analyzer.train_and_evaluate(df)
    
    # Analyze errors
    results_df = analyzer.analyze_errors(X_test, y_test, y_pred, y_proba, emojis_test, num_examples=500)
    
    # Generate dashboard
    output_file = analyzer.generate_comprehensive_dashboard(
        cm, 
        output_file="../comprehensive_error_analysis.html"
    )
    
    print("\n" + "=" * 60)
    print("✨ ANALYSIS COMPLETE!")
    print(f"📊 Dashboard generated: {os.path.abspath(output_file)}")
    print("=" * 60)
    
    return output_file

if __name__ == "__main__":
    output_path = main()