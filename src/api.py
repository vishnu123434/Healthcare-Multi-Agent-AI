from flask import Flask, render_template, request, jsonify

from workflow import app

app_flask = Flask(
    __name__,
    template_folder="../templates",
    static_folder="../static"
)


@app_flask.route("/")
def home():
    return render_template("index.html")


@app_flask.route("/chat", methods=["POST"])
def chat():

    question = request.json["question"]

    result = app.invoke({
        "question": question
    })

    return jsonify({
        "answer": result["answer"]
    })


if __name__ == "__main__":
    app_flask.run(debug=True, use_reloader=False)