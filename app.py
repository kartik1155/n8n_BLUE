# # This is a sample Python script.
#
# # Press ⌃R to execute it or replace it with your code.
# # Press Double ⇧ to search everywhere for classes, files, tool windows, actions, and settings.
#
#
# def print_hi(name):
#     # Use a breakpoint in the code line below to debug your script.
#     print(f'Hi, {name}')  # Press ⌘F8 to toggle the breakpoint.
#
#
# # Press the green button in the gutter to run the script.
# if __name__ == '__main__':
#     print_hi('PyCharm')
#
# # See PyCharm help at https://www.jetbrains.com/help/pycharm/

import os
import nltk
from flask import Flask, request, jsonify
from nltk.translate.bleu_score import sentence_bleu
from rouge_score import rouge_scorer

# Pre-download required NLTK data for Render's environment
nltk.download('punkt')
nltk.download('punkt_tab')

app = Flask(__name__)


@app.route('/calculate-metrics', methods=['POST'])
def calculate():
    data = request.get_json()

    if not data or 'reference' not in data or 'hypothesis' not in data:
        return jsonify({"error": "Missing reference or hypothesis"}), 400

    reference_text = data['reference']
    hypothesis_text = data['hypothesis']

    # Tokenize for BLEU
    ref_tokens = nltk.word_tokenize(reference_text.lower())
    hyp_tokens = nltk.word_tokenize(hypothesis_text.lower())

    # Calculate BLEU-4 Score
    bleu = sentence_bleu([ref_tokens], hyp_tokens)

    # Calculate ROUGE-L Score
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    rouge = scorer.score(reference_text, hypothesis_text)

    return jsonify({
        "bleu_score": round(bleu, 4),
        "rouge_l": round(rouge['rougeL'].fmeasure, 4),
        "status": "success"
    })


if __name__ == '__main__':
    # Render provides a PORT environment variable
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
