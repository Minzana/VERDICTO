import joblib

# Load the trained model and encoders
pipeline = joblib.load("mlp_model_judgment.pkl")  # Assumed to include TF-IDF and MLP
label_encoder = joblib.load("label_encoder.pkl")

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

if __name__ == "__main__":
    # Take user input
    case_description = input("Enter the case details: ").strip()
    
    # Get prediction
    predicted_judgment, ipc_sections = predict_judgment(case_description)
    
    # Display results
    print(f"\nPredicted Judgment: {predicted_judgment}")
    print(f"Predicted IPC Sections: {', '.join(ipc_sections)}")
