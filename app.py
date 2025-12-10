from flask import Flask, render_template, request
import PyPDF2
import nltk
from nltk.corpus import stopwords
import re
import heapq

# Download punkt tokenizer the first time (safe to call multiple times)
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

app = Flask(__name__)


def extract_text_from_pdf(file_stream) -> str:
    """Extract text from an uploaded PDF file."""
    reader = PyPDF2.PdfReader(file_stream)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text


def summarize_text(text: str, max_sentences: int = 5) -> str:
    """
    Simple extractive summarizer:
    - splits into sentences
    - scores sentences based on word frequency
    - picks top N sentences
    """
    # Clean text
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()

    if not text:
        return "No readable text found in the PDF."

    # Split into sentences
    sentences = nltk.sent_tokenize(text)
    if len(sentences) <= max_sentences:
        # If text is already short, just return it
        return " ".join(sentences)

    # Create word frequency table
    words = re.findall(r'\w+', text.lower())

    # ✅ use NLTK stopwords (now safely downloaded at the top)
    stop_words = set(stopwords.words('english'))

    word_frequencies = {}
    for word in words:
        if word not in stop_words:
            word_frequencies[word] = word_frequencies.get(word, 0) + 1

    if not word_frequencies:
        return "Could not compute a summary (no meaningful words)."

    # Normalize frequencies
    max_freq = max(word_frequencies.values())
    for word in word_frequencies:
        word_frequencies[word] = word_frequencies[word] / max_freq

    # Score sentences
    sentence_scores = {}
    for sent in sentences:
        sent_lower = sent.lower()
        for word in word_frequencies:
            if word in sent_lower:
                sentence_scores[sent] = sentence_scores.get(sent, 0) + word_frequencies[word]

    # Pick top N sentences
    summary_sentences = heapq.nlargest(max_sentences, sentence_scores, key=sentence_scores.get)
    summary = " ".join(summary_sentences)
    return summary




@app.route('/', methods=['GET', 'POST'])
def index():
    summary = None
    error = None

    if request.method == 'POST':
        if 'pdf_file' not in request.files:
            error = "No file part in the request."
        else:
            file = request.files['pdf_file']
            if file.filename == '':
                error = "No file selected."
            elif not file.filename.lower().endswith('.pdf'):
                error = "Please upload a PDF file."
            else:
                try:
                    text = extract_text_from_pdf(file)
                    summary = summarize_text(text, max_sentences=5)
                except Exception as e:
                    error = f"Error processing PDF: {e}"

    return render_template('index.html', summary=summary, error=error)


if __name__ == '__main__':
    # Run in debug mode for development
    app.run(debug=True)
