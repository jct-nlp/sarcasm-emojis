#!/usr/bin/env python3
"""
Simple Word Highlighter for Sentiment Analysis - No Stopwords
Clean, focused visualization that highlights only meaningful sentiment words
"""

import re
import html
from typing import Dict, List, Tuple, Set

class SimpleWordHighlighter:
    """
    Simple, effective word highlighter that filters out stopwords and focuses on sentiment
    """
    
    def __init__(self, min_importance_threshold: float = 0.2):
        self.min_importance_threshold = min_importance_threshold
        self.stopwords = self._get_stopwords()
        
    def _get_stopwords(self) -> Set[str]:
        """Get comprehensive stopwords list"""
        return {
            # Basic English stopwords
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
            'by', 'as', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
            'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can',
            'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them',
            'my', 'your', 'his', 'her', 'its', 'our', 'their', 'this', 'that', 'these', 'those',
            'here', 'there', 'where', 'when', 'why', 'how', 'what', 'which', 'who', 'whom',
            'all', 'any', 'some', 'no', 'not', 'only', 'own', 'same', 'so', 'than', 'too',
            'very', 'just', 'now', 'then', 'once', 'also', 'get', 'got', 'go', 'going',
            'come', 'came', 'see', 'saw', 'look', 'know', 'think', 'say', 'tell', 'give',
            'take', 'make', 'use', 'work', 'first', 'last', 'new', 'old', 'way', 'time',
            'day', 'year', 'people', 'man', 'woman', 'child', 'life', 'hand', 'part', 'place',
            
            # Social media common words
            'like', 'oh', 'um', 'yeah', 'yes', 'no', 'ok', 'thanks', 'please', 'sorry',
            'hello', 'hi', 'hey', 'rt', 'via',
            
            # Articles and determiners that usually don't carry sentiment
            'each', 'every', 'both', 'either', 'neither', 'much', 'many', 'most', 'more',
            'less', 'few', 'little', 'enough', 'several', 'such'
        }
    
    def is_meaningful_word(self, word: str, importance: float) -> bool:
        """Check if word should be highlighted"""
        
        # Skip if below threshold
        if abs(importance) < self.min_importance_threshold:
            return False
        
        # Check if this looks like an emoji (contains = or : and is short)
        is_emoji = bool(re.search(r'[=:;><(){}[\]\\|/^*+~`@#$%&-]', word)) and len(word) <= 5
        
        if is_emoji:
            # For emojis, always highlight if above threshold
            return True
        
        # Clean the word for regular text processing
        clean_word = re.sub(r'[^\w]', '', word.lower())
        
        # Skip short words unless very important
        if len(clean_word) < 3 and abs(importance) < 0.5:
            return False
            
        # Skip stopwords unless very important
        if clean_word in self.stopwords and abs(importance) < 0.4:
            return False
            
        # Skip if purely numeric
        if clean_word.isdigit():
            return False
            
        # Must contain at least one letter (for non-emojis)
        if not re.search(r'[a-zA-Z]', clean_word):
            return False
            
        return True
    
    def get_word_color(self, importance: float, sentiment_type: str = "sarcastic") -> str:
        """Get background color for word based on importance"""
        
        abs_imp = abs(importance)
        
        if sentiment_type.lower() == "sarcastic":
            if importance > 0:  # Contributes to sarcastic
                if abs_imp >= 0.6:
                    return "#FF4500"  # Strong orange-red
                elif abs_imp >= 0.3:
                    return "#FFA500"  # Medium orange
                else:
                    return "#FFFACD"  # Light yellow
            else:  # Contributes against sarcastic
                if abs_imp >= 0.6:
                    return "#4169E1"  # Strong blue
                elif abs_imp >= 0.3:
                    return "#87CEEB"  # Medium blue
                else:
                    return "#F0F8FF"  # Light blue
        else:  # General sentiment
            if importance > 0:  # Positive
                if abs_imp >= 0.6:
                    return "#2E8B57"  # Strong green
                elif abs_imp >= 0.3:
                    return "#90EE90"  # Medium green
                else:
                    return "#F0FFF0"  # Light green
            else:  # Negative
                if abs_imp >= 0.6:
                    return "#DC143C"  # Strong red
                elif abs_imp >= 0.3:
                    return "#FFB6C1"  # Medium red
                else:
                    return "#FFF5F5"  # Light red
    
    def highlight_text(self, text: str, word_scores: Dict[str, float], sentiment_type: str = "sarcastic") -> str:
        """
        Create HTML highlighted text
        
        Args:
            text: Original text
            word_scores: Dictionary of {word: importance_score}
            sentiment_type: Type of sentiment analysis
            
        Returns:
            HTML string with highlighted words
        """
        
        # Create mapping of words to scores (handle different cases)
        score_map = {}
        for word, score in word_scores.items():
            if self.is_meaningful_word(word, score):
                clean_word = re.sub(r'[^\w]', '', word.lower())
                score_map[word.lower()] = score
                score_map[clean_word] = score
        
        if not score_map:
            return f"<p style='padding: 20px; background: #f8f9fa; border-radius: 8px;'>{html.escape(text)}</p>"
        
        # Split text into words while preserving spaces and punctuation
        tokens = re.findall(r'\S+|\s+', text)
        
        html_parts = []
        meaningful_words_found = []
        
        for token in tokens:
            if token.isspace():
                html_parts.append(token)
                continue
                
            # Check if this word has a score
            clean_token = re.sub(r'[^\w]', '', token.lower())
            score = score_map.get(token.lower()) or score_map.get(clean_token)
            
            if score:
                color = self.get_word_color(score, sentiment_type)
                direction = "→ Sarcastic" if score > 0 else "→ Non-Sarcastic"
                tooltip = f"{token}: {score:+.3f} {direction}"
                
                html_parts.append(
                    f'<span style="background-color: {color}; padding: 2px 5px; margin: 1px; '
                    f'border-radius: 3px; cursor: pointer; transition: all 0.2s;" '
                    f'title="{html.escape(tooltip)}" '
                    f'onmouseover="this.style.transform=\'scale(1.05)\'" '
                    f'onmouseout="this.style.transform=\'scale(1)\'">'
                    f'{html.escape(token)}</span>'
                )
                meaningful_words_found.append((token, score))
            else:
                html_parts.append(html.escape(token))
        
        # Wrap in styled container
        highlighted_text = ''.join(html_parts)
        
        # Create summary of meaningful words
        meaningful_words_found.sort(key=lambda x: abs(x[1]), reverse=True)
        top_words = meaningful_words_found[:5]
        
        summary = ""
        if top_words:
            summary_items = [f"{word} ({score:+.2f})" for word, score in top_words]
            summary = f"<p style='margin-top: 15px; font-size: 14px; color: #666;'><strong>Key words:</strong> {', '.join(summary_items)}</p>"
        
        filter_info = f"<p style='font-size: 12px; color: #888; margin-top: 10px;'>📝 Showing {len(meaningful_words_found)} meaningful words (filtered {len(word_scores) - len(meaningful_words_found)} stopwords)</p>"
        
        return f"""
        <div style="background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); margin: 10px 0; font-family: 'Segoe UI', sans-serif;">
            <div style="font-size: 16px; line-height: 1.6; background: #fafafa; padding: 15px; border-radius: 8px; border-left: 4px solid #007bff;">
                {highlighted_text}
            </div>
            {summary}
            {filter_info}
        </div>
        """
    
    def create_complete_html(self, text: str, word_scores: Dict[str, float], title: str = "Sentiment Analysis") -> str:
        """Create complete HTML page with highlighting"""
        
        highlighted_content = self.highlight_text(text, word_scores)
        
        return f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>{title}</title>
            <meta charset="UTF-8">
            <style>
                body {{
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    max-width: 800px;
                    margin: 0 auto;
                    padding: 20px;
                    background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
                    min-height: 100vh;
                }}
                .header {{
                    text-align: center;
                    background: white;
                    padding: 30px;
                    border-radius: 15px;
                    margin-bottom: 20px;
                    box-shadow: 0 5px 15px rgba(0,0,0,0.1);
                }}
                .legend {{
                    background: white;
                    padding: 20px;
                    border-radius: 10px;
                    margin: 20px 0;
                    box-shadow: 0 2px 10px rgba(0,0,0,0.1);
                }}
                .legend-item {{
                    display: inline-block;
                    margin: 5px 15px 5px 0;
                    font-size: 14px;
                }}
                .legend-color {{
                    display: inline-block;
                    width: 20px;
                    height: 20px;
                    border-radius: 3px;
                    margin-right: 8px;
                    vertical-align: middle;
                    border: 1px solid #ddd;
                }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>{title}</h1>
                <p>Enhanced visualization focusing on meaningful words</p>
            </div>
            
            <div class="legend">
                <h3>🎨 Color Guide:</h3>
                <div class="legend-item">
                    <span class="legend-color" style="background: #FF4500;"></span>
                    <strong>Strong Sarcastic</strong> (High positive score)
                </div>
                <div class="legend-item">
                    <span class="legend-color" style="background: #FFA500;"></span>
                    <strong>Mild Sarcastic</strong> (Medium positive score)
                </div>
                <div class="legend-item">
                    <span class="legend-color" style="background: #4169E1;"></span>
                    <strong>Strong Non-Sarcastic</strong> (High negative score)
                </div>
                <div class="legend-item">
                    <span class="legend-color" style="background: #87CEEB;"></span>
                    <strong>Mild Non-Sarcastic</strong> (Medium negative score)
                </div>
            </div>
            
            {highlighted_content}
            
            <div style="background: white; padding: 15px; border-radius: 10px; margin-top: 20px; font-size: 12px; color: #666; text-align: center;">
                💡 Hover over highlighted words to see importance scores. Common stopwords have been filtered out.
            </div>
        </body>
        </html>
        """

def create_example_with_mock_data():
    """Create example with realistic word importance scores"""
    
    highlighter = SimpleWordHighlighter(min_importance_threshold=0.15)
    
    # Example sarcastic text
    text = "Oh great, another wonderful meeting that could have been an email. This is exactly what I needed today."
    
    # Mock importance scores - focusing on meaningful words
    # Positive scores = contributes to sarcasm, Negative = contributes to non-sarcasm
    word_scores = {
        'great': 0.85,      # Strong sarcasm indicator
        'wonderful': 0.78,   # Strong sarcasm indicator  
        'exactly': 0.92,     # Very strong sarcasm indicator
        'another': 0.45,     # Moderate sarcasm (annoyance)
        'meeting': -0.25,    # Neutral/slightly non-sarcastic
        'email': -0.18,      # Neutral
        'needed': 0.35,      # Mild sarcasm in this context
        'today': -0.12,      # Neutral
        # Stopwords like 'oh', 'that', 'could', 'have', 'been', 'an', 'this', 'is', 'what', 'i' will be filtered
    }
    
    print("🎯 EXAMPLE: Sarcastic Text Analysis (Stopwords Filtered)")
    print("=" * 60)
    print(f"Original text: {text}")
    print(f"Total word scores provided: {len(word_scores)}")
    
    # Show which words will be highlighted
    meaningful_words = [(word, score) for word, score in word_scores.items() 
                       if highlighter.is_meaningful_word(word, score)]
    meaningful_words.sort(key=lambda x: abs(x[1]), reverse=True)
    
    print(f"Meaningful words to highlight: {len(meaningful_words)}")
    print("Top words by importance:")
    for word, score in meaningful_words[:5]:
        direction = "Sarcastic" if score > 0 else "Non-Sarcastic"
        print(f"  • {word}: {score:+.3f} → {direction}")
    
    # Create HTML visualization
    html_content = highlighter.create_complete_html(
        text, 
        word_scores, 
        "Sarcasm Detection - Stopwords Filtered"
    )
    
    # Save to file
    filename = "/Users/chayaliebeskind/Projects/jct-lab/sarcasm-emojis/clean_sentiment_visualization.html"
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(html_content)
        print(f"\n✅ Clean visualization saved: {filename}")
    except Exception as e:
        print(f"❌ Could not save file: {e}")
    
    # Create simple inline version (for notebook display)
    inline_html = highlighter.highlight_text(text, word_scores)
    print(f"\n📱 Inline HTML preview:")
    print("-" * 40)
    # Print a text representation
    highlighted_words = []
    for word, score in meaningful_words:
        if abs(score) > 0.3:
            marker = "🔥" if score > 0 else "❄️"
            highlighted_words.append(f"{marker}{word}")
        else:
            highlighted_words.append(f"📝{word}")
    
    print(f"Key highlighted words: {', '.join(highlighted_words)}")
    print("-" * 40)
    
    return filename

def demo_integration_with_lime_shap():
    """Demo how to integrate with LIME/SHAP results"""
    
    print("\n" + "=" * 60)
    print("🔗 INTEGRATION EXAMPLE: How to use with LIME/SHAP")
    print("=" * 60)
    
    code_example = '''
# Integration with LIME explanation
def visualize_lime_clean(text, lime_explanation, save_html=True):
    """Clean LIME visualization without stopwords"""
    
    highlighter = SimpleWordHighlighter(min_importance_threshold=0.2)
    
    # Extract word scores from LIME
    word_scores = {}
    for word, importance in lime_explanation.as_list():
        word_scores[word.strip()] = importance
    
    # Create clean visualization
    if save_html:
        html_content = highlighter.create_complete_html(
            text, word_scores, "LIME Analysis - Clean"
        )
        with open("lime_clean.html", 'w') as f:
            f.write(html_content)
    
    # Return inline version for notebook
    return highlighter.highlight_text(text, word_scores)

# Usage in your notebook:
# clean_viz = visualize_lime_clean(sample_text, lime_exp)
# display(HTML(clean_viz))
'''
    
    print(code_example)
    
    print("\n✨ BENEFITS OF CLEAN VISUALIZATION:")
    print("✅ Removes distracting stopwords like 'the', 'and', 'you'")
    print("✅ Focuses attention on sentiment-bearing words")
    print("✅ Cleaner, more readable output")
    print("✅ Better for presentations and reports")
    print("✅ Highlights truly important words")
    print("✅ Maintains all LIME/SHAP functionality")

if __name__ == "__main__":
    # Create example
    filename = create_example_with_mock_data()
    
    # Show integration example
    demo_integration_with_lime_shap()
    
    print(f"\n🎉 CLEAN VISUALIZATION COMPLETE!")
    print(f"📁 Open this file in your browser: {filename}")
    print(f"💡 Copy the integration code above into your notebook for clean LIME/SHAP visualizations!")