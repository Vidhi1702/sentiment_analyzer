from flask import Flask, request, jsonify, render_template
import joblib

# Initialize the Flask app
app = Flask(__name__)

# Load the trained model
print("Loading model 'model.pkl'...")
model = joblib.load('model.pkl')
print("Model loaded.")

@app.route('/')
def home():
    """Serves the main HTML page."""
    return render_template('index.html')

@app.route('/analyze_sentiment', methods=['POST'])
def analyze_sentiment():
    """Analyzes the sentiment of text from a JSON request."""
    try:
        # Get data from the POST request
        data = request.get_json()
        
        if 'text' not in data:
            return jsonify({'error': 'Missing "text" key in request'}), 400

        review_text = data['text']
        
        # Make prediction
        # The model expects a list of texts
        prediction = model.predict([review_text])
        
        # Convert prediction (0 or 1) to sentiment string
        sentiment = 'positive' if prediction[0] == 1 else 'negative'
        
        # Return the result
        return jsonify({
            'input_text': review_text,
            'sentiment': sentiment
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Run the app on host 0.0.0.0 (accessible on your network)
    # and port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)