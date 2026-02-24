from flask import Flask, render_template, request, jsonify
from risk_engine import analyze_portfolio

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    if not data or "holdings" not in data:
        return jsonify({"error": "Missing 'holdings' in request body."}), 400

    holdings = data["holdings"]
    if not holdings:
        return jsonify({"error": "Holdings list is empty."}), 400

    for h in holdings:
        if not h.get("ticker") or not h.get("quantity"):
            return jsonify({"error": "Each holding must have a 'ticker' and 'quantity'."}), 400
        try:
            h["quantity"] = float(h["quantity"])
        except (ValueError, TypeError):
            return jsonify({"error": f"Invalid quantity for {h['ticker']}."}), 400
        if h["quantity"] <= 0:
            return jsonify({"error": f"Quantity for {h['ticker']} must be positive."}), 400

    try:
        results = analyze_portfolio(holdings)
        return jsonify(results)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Analysis failed: {str(e)}"}), 500


if __name__ == "__main__":
    import os
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    port = int(os.environ.get("PORT", 5050))
    app.run(debug=debug, host="0.0.0.0", port=port)
