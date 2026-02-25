from flask import Flask, render_template, request, redirect, url_for, session,jsonify
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import joblib

app = Flask(__name__)
app.secret_key = "your_secret_key"
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)

# IPC section mapping dictionary
ipc_mapping = {
    "guilty of theft": ["Section 378", "Section 379"],
    "guilty of causing grievous hurt": ["Section 320", "Section 325"],
    "guilty of public mischief": ["Section 505"],
    "guilty of criminal intimidation": ["Section 503", "Section 506"],
    "guilty of bribery": ["Section 171B", "Section 171E"],
    "guilty of forgery": ["Section 463", "Section 465"],
    "guilty of rioting": ["Section 147", "Section 148"],
    "guilty of causing death by negligence": ["Section 304A"],
    "guilty of criminal trespass": ["Section 441", "Section 447"],
    "guilty of sexual harassment": ["Section 354A"]
}

    # Load the trained model and encoders
try:
    pipeline = joblib.load("mlp_model_judgment.pkl")
    label_encoder = joblib.load("label_encoder.pkl")
except Exception as e:
    print("Error loading ML model or encoder:", e)
    pipeline, label_encoder = None, None

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)

# Create database tables
with app.app_context():
    db.create_all()

@app.route('/')
def home():
    if 'user' in session:
        return render_template('home.html', username=session['user'])
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = User.query.filter_by(username=username).first()

        if user and check_password_hash(user.password, password):
            session['user'] = username
            return redirect(url_for('home'))
        else:
            return "Invalid username or password"

    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        hashed_password = generate_password_hash(password, method='pbkdf2:sha256')

        if User.query.filter_by(username=username).first():
            return "Username already exists"

        new_user = User(username=username, password=hashed_password)
        db.session.add(new_user)
        db.session.commit()

        return redirect(url_for('login'))

    return render_template('signup.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route("/prediction", methods=["GET"])
def prediction():
    return render_template("prediction.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    case_details = data.get("case_details", "").strip()
    
    if not case_details:
        return jsonify({"judgment": "No input provided", "ipc": ["None"]})

    judgment, ipc = aipredictor(case_details)  # Replace with AI model later
    return jsonify({"judgment": judgment, "ipc": ipc})



def predict_judgment(case_description):
    """
    Predicts the judgment and corresponding IPC sections for a given case description.
    :param case_description: str, the input legal case description
    :return: Tuple (Predicted judgment, IPC sections)
    """

    # Predict judgment
    predicted_judgment = pipeline.predict([case_description])
    judgment_label = label_encoder.inverse_transform(predicted_judgment)[0]

    # Extract relevant part of the judgment for IPC mapping
    judgment_label_clean = judgment_label.split(".")[0].lower()

    # Fetch IPC Sections from mapping
    detected_ipc_sections = ipc_mapping.get(judgment_label_clean, ["Unknown"])

    return judgment_label, detected_ipc_sections


def aipredictor(case_details):

    case_description = case_details.strip()
        
        # Get prediction
    predicted_judgment, ipc_sections = predict_judgment(case_description)
    
    # Display results
    print(f"\nPredicted Judgment: {predicted_judgment}")
    print(f"Predicted IPC Sections: {', '.join(ipc_sections)}")

    return predicted_judgment,ipc_sections


@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))

if __name__ == '__main__':
    app.run(debug=True)
