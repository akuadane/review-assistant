from flask import Flask, jsonify, request
from flask_cors import CORS
import random
from dotenv import load_dotenv
from dedalus_labs import AsyncDedalus, DedalusRunner
from model_services import predict_orientation_xlm_roberta, predict_orientation

load_dotenv()



app = Flask(__name__)
CORS(app)

client = AsyncDedalus()
runner = DedalusRunner(client)

# Test data samples (actual_orientation uses model scale: -1, 0, 1)
TEST_SAMPLES = [
    {
        "id": 1,
        "text": "El artículo aborda un problema contingente y muy relevante, e incluye tanto un diagnóstico nacional de uso de buenas prácticas como una solución. El lenguaje es adecuado. El artículo se siente como la concatenación de tres artículos diferentes.",
        "confidence": 4,
        "evaluation": 1,
        "actual_orientation": 0,
        "language": "es"
    },
    {
        "id": 2,
        "text": "This paper aims to show new deployment alternative for recommender systems. It's a good job. It is clear and very detailed. There are inconsistencies in the notation that should be improved.",
        "confidence": 3,
        "evaluation": 2,
        "actual_orientation": 1,
        "language": "en"
    },
    {
        "id": 3,
        "text": "The paper is well structured. It follows a logical sequence of sections. The paper does not fit the conference template. The English grammar is poor and makes the paper difficult to read.",
        "confidence": 3,
        "evaluation": 0,
        "actual_orientation": -1,
        "language": "en"
    },
    {
        "id": 4,
        "text": "Se realiza un trabajo de modelamiento de encriptación cuántica novedosa. No veo aspectos negativos, muy buen trabajo.",
        "confidence": 4,
        "evaluation": 2,
        "actual_orientation": 1,
        "language": "es"
    },
    {
        "id": 5,
        "text": "Novedosa propuesta. Bien estructurada. Correctamente escrita. Solo sugiero explicar con más detalle la función trapezoidal. Artículo no está en el formato pedido.",
        "confidence": 4,
        "evaluation": 2,
        "actual_orientation": 1,
        "language": "es"
    },
    {
        "id": 6,
        "text": "El artículo detalla una propuesta de gestión de requisitos basada en KAIZEN. Entiendo que al artículo le falta trabajo por desarrollar, con el fin de validar la propuesta.",
        "confidence": 5,
        "evaluation": -2,
        "actual_orientation": -1,
        "language": "es"
    },
    {
        "id": 7,
        "text": "This manuscript addresses an interesting solution based in machine learning techniques. The manuscript is well-written and results are robust. A confusion matrix could clarify results.",
        "confidence": 4,
        "evaluation": 2,
        "actual_orientation": 1,
        "language": "en"
    },
    {
        "id": 8,
        "text": "Interesante propuesta en un ambiente de desarrollo de software. Falta trabajo relacionado. Revisar redacción. No está en formato pedido.",
        "confidence": 3,
        "evaluation": 2,
        "actual_orientation": 0,
        "language": "es"
    },
    {
        "id": 9,
        "text": "Un trabajo muy claro, preciso y de alto nivel.",
        "confidence": 4,
        "evaluation": 2,
        "actual_orientation": 1,
        "language": "es"
    },
    {
        "id": 10,
        "text": "Se observan varias inconsistencias a lo largo del trabajo. Se habla de inteligencia de negocios pero no se presenta un analista experto. Faltan referencias de trabajos relacionados.",
        "confidence": 4,
        "evaluation": -1,
        "actual_orientation": -1,
        "language": "es"
    }
]

# Orientation labels mapping (model predicts -1, 0, 1)
ORIENTATION_LABELS = {
    -1: "Negative", 
    0: "Neutral",
    1: "Positive"
}

def dummy_predict(text: str, confidence: int, evaluation: int) -> dict:
    """
    Simulate model prediction with dummy logic.
    In production, this would use the actual trained model.
    Returns orientation in [-1, 0, 1] scale.
    """
    # Simple heuristic for demo purposes
    # Combine text sentiment hints with numerical features
    
    positive_words = ["good", "excellent", "clear", "interesting", "novel", "well", 
                      "bueno", "excelente", "claro", "interesante", "novedoso", "bien"]
    negative_words = ["poor", "bad", "unclear", "inconsistent", "missing", "error",
                      "pobre", "malo", "confuso", "inconsistente", "falta", "error"]
    
    text_lower = text.lower()
    pos_count = sum(1 for w in positive_words if w in text_lower)
    neg_count = sum(1 for w in negative_words if w in text_lower)
    
    # Weighted score calculation
    text_score = (pos_count - neg_count) * 0.3
    eval_score = evaluation * 0.25  # Scale down since evaluation is -2 to 2
    conf_factor = (confidence - 3) * 0.1
    
    raw_score = text_score + eval_score + conf_factor
    
    # Clamp to orientation range [-1, 0, 1] and add some randomness for demo
    predicted_orientation = max(-1, min(1, round(raw_score + random.uniform(-0.3, 0.3))))
    
    # Calculate confidence percentage (simulated)
    model_confidence = random.uniform(0.65, 0.95)
    
    return {
        "predicted_orientation": int(predicted_orientation),
        "orientation_label": ORIENTATION_LABELS[int(predicted_orientation)],
        "model_confidence": round(model_confidence, 2)
    }

def check_misalignment(predicted_orientation: int, evaluation: int, confidence: int, model_confidence: float) -> dict:
    """
    Check if there's a misalignment between prediction and inputs.
    
    Alignment rules:
    1. Aligned when signs are similar (both positive, both negative, or both zero)
    2. If model_confidence > 50%, multiply predicted by 2 to treat it as extreme
    
    Args:
        predicted_orientation: Model prediction in [-1, 0, 1] range
        evaluation: Reviewer's evaluation in [-2, 2] range (already mapped to sign)
        confidence: Reviewer's confidence (1-5)
        model_confidence: Model's probability/confidence (0-1)
    """
    # If probability > 50%, treat prediction as extreme (multiply by 2)
    effective_predicted = predicted_orientation * 2 if model_confidence > 0.50 else predicted_orientation
    
    # Get signs for comparison
    def get_sign(value):
        if value > 0:
            return 1
        elif value < 0:
            return -1
        return 0
    
    pred_sign = get_sign(effective_predicted)
    eval_sign = get_sign(evaluation)
    
    # Aligned when signs match (both positive, both negative, or both zero)
    is_aligned = pred_sign == eval_sign
    is_misaligned = not is_aligned
    
    # Calculate alignment difference for scoring
    alignment_diff = abs(effective_predicted - evaluation)
    
    # Determine if needs attention
    needs_attention = is_misaligned or confidence <= 2
    
    # Generate reason
    reasons = []
    orientation_names = {-1: "Negative", 0: "Neutral", 1: "Positive"}
    sign_names = {-1: "negative", 0: "neutral", 1: "positive"}
    
    if is_misaligned:
        pred_name = orientation_names.get(predicted_orientation, str(predicted_orientation))
        extreme_note = " (treated as extreme due to high confidence)" if model_confidence > 0.50 else ""
        reasons.append(f"Predicted orientation ({pred_name}, {sign_names[pred_sign]} sign{extreme_note}) conflicts with evaluation ({sign_names[eval_sign]} sign)")
    if confidence <= 2:
        reasons.append(f"Low confidence score ({confidence}/5) indicates reviewer uncertainty")
    if len(reasons) == 0:
        reasons.append("Review appears consistent - no concerns detected")
    
    return {
        "is_misaligned": is_misaligned,
        "needs_attention": needs_attention,
        "alignment_diff": alignment_diff,
        "misalignment_score": alignment_diff if is_misaligned else 0,
        "effective_predicted": effective_predicted,
        "reason": " | ".join(reasons)
    }

@app.route('/api/test-samples', methods=['GET'])
def get_test_samples():
    """Return list of test samples for dropdown."""
    samples = [{"id": s["id"], "preview": s["text"][:80] + "..."} for s in TEST_SAMPLES]
    return jsonify(samples)

@app.route('/api/test-sample/<int:sample_id>', methods=['GET'])
def get_test_sample(sample_id: int):
    """Return a specific test sample."""
    sample = next((s for s in TEST_SAMPLES if s["id"] == sample_id), None)
    if sample:
        return jsonify(sample)
    return jsonify({"error": "Sample not found"}), 404

@app.route('/api/predict-orientation', methods=['POST'])
def predict_orientation_route():
    """Predict the orientation of a review."""
    data = request.json
    text = data.get('text', '')
    confidence = data.get('confidence', 3)
    prediction, probabilities = predict_orientation(text, confidence)
    print(probabilities, prediction)
    return jsonify({
        "prediction": int(prediction),
        "probabilities": probabilities.tolist(),
        "orientation_label": ORIENTATION_LABELS[int(prediction)]
    })

@app.route('/api/analyze', methods=['POST'])
async def analyze_review():
    """Analyze a review and return predictions."""
    data = request.json
    
    text = data.get('text', '')
    confidence = data.get('confidence', 3)
    evaluation = data.get('evaluation', 0)
    model_type = data.get('model', 'xlmr')  # Default to xlmr
    
    if not text.strip():
        return jsonify({"error": "Review text is required"}), 400
    
    # Get prediction based on selected model
    if model_type == 'tfidf_lr':
        predicted_label, probabilities = predict_orientation(text, confidence)
        print("TF-IDF LR prediction", predicted_label, probabilities)
    else:
        predicted_label, probabilities = predict_orientation_xlm_roberta(text, confidence)
        print("XLM-RoBERTa prediction", predicted_label, probabilities)
    
    model_confidence = float(max(probabilities))  # Max probability as confidence
    
    prediction = {
        "predicted_orientation": int(predicted_label),
        "orientation_label": ORIENTATION_LABELS[int(predicted_label)],
        "model_confidence": round(model_confidence, 2),
        "model_used": "TF-IDF Logistic Regression" if model_type == 'tfidf_lr' else "XLM-RoBERTa"
    }
    # Check misalignment - pass original evaluation (not mapped) since we compare signs
    # evaluation is [-2, 2], predicted is [-1, 1]
    misalignment = check_misalignment(
        prediction['predicted_orientation'],
        evaluation,  # Use original evaluation for sign comparison
        confidence,
        model_confidence  # Pass model confidence for extreme prediction check
    )
    reason  = await get_reasoning(text, confidence, evaluation, predicted_label, probabilities, ORIENTATION_LABELS[int(predicted_label)])
    misalignment['reason'] = reason
    return jsonify({
        "prediction": prediction,
        "misalignment": misalignment,
        "input": {
            "text_length": len(text),
            "confidence": confidence,
            "evaluation": evaluation
        }
    })

async def get_reasoning(review_text: str, confidence: int, evaluation: int, predicted_orientation: int, probabilities: list[float], labels: list[str]) -> dict:
    """
    Get reasoning for a review.
    """
    prompt = f"""
    You are a helpful assistant that analyzes reviews and provides reasoning for the predicted orientation.
    You are given a review text, confidence, evaluation, predicted orientation, probabilities, and labels.
    You need to analyze the review text and provide a reasoning for the predicted orientation in ONE paragraph.
    
    Review text is the text fo the review given by the reviewer. It has the comment left for authors and might include text for the editors. 
    Confidence is the confidence score given by the reviewer. It is a score between 1 and 5.
    Evaluation is the evaluation score given by the reviewer. It is a score between -2 and 2.
    Predicted orientation is the predicted orientation of the review WITH A TWITST. It is score between -1 and 1. -1 means the review is strongly negative, 0 means the review is neutral, 1 means the review is strongly positive.
    Probabilities are the probabilities of the predicted orientation. It is a list of probabilities.
    Labels are the labels of the predicted orientation. It is a list of labels.

    The review text is: {review_text}
    The confidence is: {confidence}
    The evaluation is: {evaluation}
    The predicted orientation is: {predicted_orientation}
    The probabilities are: {probabilities}
    The labels are: {labels}
    """
    global runner

    response = await runner.run(
        input=prompt,
        model="openai/gpt-4o-mini"
    )

    return response.final_output


@app.route('/api/health', methods=['GET'])
async def health_check():
    """Health check endpoint."""
    reason = await get_reasoning("This is a sample review text.", 3, 0, 0, [0.1, 0.2, 0.3, 0.4], ["Negative", "Neutral", "Positive", "Strongly Positive"])
    print(reason)
    return jsonify({"status": "healthy", "message": reason})

if __name__ == '__main__':
    app.run(debug=True, port=5001)

