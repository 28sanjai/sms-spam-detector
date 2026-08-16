from flask import Flask, render_template, request
import pickle


# ======================================================================
# FLASK APPLICATION
# ======================================================================

app = Flask(__name__)


# ======================================================================
# LOAD TRAINED MODEL
# ======================================================================

with open("model.pkl", "rb") as file:
    model = pickle.load(file)


# ======================================================================
# LOAD TF-IDF VECTORIZER
# ======================================================================

with open("vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)


# ======================================================================
# HOME PAGE
# ======================================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ======================================================================
# SPAM PREDICTION
# ======================================================================

@app.route("/predict", methods=["POST"])
def predict():

    # Get message from website
    message = request.form.get("message", "").strip()

    # Check empty message
    if not message:

        return render_template(
            "index.html",
            error="Please enter a message."
        )


    # Convert message into TF-IDF
    message_vector = vectorizer.transform(
        [message]
    )


    # Predict
    prediction = model.predict(
        message_vector
    )[0]


    # Get probability
    probability = model.predict_proba(
        message_vector
    )[0]


    # Spam probability
    spam_probability = probability[1] * 100


    # Check result
    if prediction == 1:

        result = "SPAM"

        result_message = "This message looks like SPAM."

    else:

        result = "HAM"

        result_message = "This message looks safe."


    # Send result to HTML
    return render_template(
        "index.html",
        message=message,
        result=result,
        result_message=result_message,
        probability=round(spam_probability, 2)
    )


# ======================================================================
# RUN APPLICATION
# ======================================================================

if __name__ == "__main__":
    app.run()