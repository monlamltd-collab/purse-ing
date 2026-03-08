"""Purse-ing — Personal Financial Budgeting & Retirement Tool"""

import os
import io
import csv
import json
import re
from datetime import datetime
from collections import defaultdict

from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
import anthropic

app = FastAPI(title="Purse-ing")

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# ---------------------------------------------------------------------------
# Serve frontend
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    with open("index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/manifest.json")
async def serve_manifest():
    return FileResponse("manifest.json", media_type="application/manifest+json")


@app.get("/sw.js")
async def serve_sw():
    return FileResponse("sw.js", media_type="application/javascript")


@app.get("/icon-192.svg")
async def serve_icon_192():
    return FileResponse("icon-192.svg", media_type="image/svg+xml")


@app.get("/icon-512.svg")
async def serve_icon_512():
    return FileResponse("icon-512.svg", media_type="image/svg+xml")


@app.get("/health")
async def health():
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# CSV parsing helpers
# ---------------------------------------------------------------------------

DATE_HEADERS = {"date", "transaction date", "posting date", "value date", "trans date", "booked date"}
DESC_HEADERS = {"description", "narrative", "details", "reference", "transaction", "memo", "transaction description", "name", "payee"}
AMOUNT_HEADERS = {"amount", "value"}
DEBIT_HEADERS = {"debit", "money out", "paid out", "withdrawals"}
CREDIT_HEADERS = {"credit", "money in", "paid in", "deposits"}


def detect_delimiter(sample: str) -> str:
    """Detect CSV delimiter from first few lines."""
    for delim in [",", "\t", ";"]:
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=delim)
            return dialect.delimiter
        except csv.Error:
            continue
    return ","


def normalise_header(h: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", h.strip().lower())


def detect_columns(headers: list[str]) -> dict:
    """Map CSV headers to date/description/amount roles."""
    mapping = {"date": None, "description": None, "amount": None, "debit": None, "credit": None}
    normalised = [normalise_header(h) for h in headers]

    for i, nh in enumerate(normalised):
        if nh in DATE_HEADERS and mapping["date"] is None:
            mapping["date"] = i
        elif nh in DESC_HEADERS and mapping["description"] is None:
            mapping["description"] = i
        elif nh in AMOUNT_HEADERS and mapping["amount"] is None:
            mapping["amount"] = i
        elif nh in DEBIT_HEADERS and mapping["debit"] is None:
            mapping["debit"] = i
        elif nh in CREDIT_HEADERS and mapping["credit"] is None:
            mapping["credit"] = i

    return mapping


def parse_amount(val: str) -> float | None:
    """Parse a monetary amount string, handling £ signs, commas, parentheses for negatives."""
    if not val or not val.strip():
        return None
    val = val.strip().replace("£", "").replace(",", "").replace(" ", "")
    # Parentheses = negative
    if val.startswith("(") and val.endswith(")"):
        val = "-" + val[1:-1]
    try:
        return float(val)
    except ValueError:
        return None


def parse_date(val: str) -> str:
    """Try common UK date formats, return ISO string."""
    val = val.strip()
    for fmt in ("%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d", "%d/%m/%y", "%d-%m-%y", "%d %b %Y", "%d %B %Y"):
        try:
            return datetime.strptime(val, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return val


def parse_csv_content(content: str) -> dict:
    """Parse a single CSV file content into transactions."""
    # Handle BOM
    if content.startswith("\ufeff"):
        content = content[1:]

    lines = content.strip().split("\n")
    if len(lines) < 2:
        return {"transactions": [], "columns": {}, "headers": []}

    sample = "\n".join(lines[:5])
    delimiter = detect_delimiter(sample)

    reader = csv.reader(io.StringIO(content), delimiter=delimiter)
    rows = list(reader)

    if not rows:
        return {"transactions": [], "columns": {}, "headers": []}

    headers = rows[0]
    mapping = detect_columns(headers)
    transactions = []

    for row in rows[1:]:
        if not row or all(not cell.strip() for cell in row):
            continue

        txn = {"date": "", "description": "", "amount": 0.0}

        # Date
        if mapping["date"] is not None and mapping["date"] < len(row):
            txn["date"] = parse_date(row[mapping["date"]])

        # Description
        if mapping["description"] is not None and mapping["description"] < len(row):
            txn["description"] = row[mapping["description"]].strip()

        # Amount — single column or debit/credit pair
        if mapping["amount"] is not None and mapping["amount"] < len(row):
            amt = parse_amount(row[mapping["amount"]])
            if amt is not None:
                txn["amount"] = amt
        elif mapping["debit"] is not None or mapping["credit"] is not None:
            debit = 0.0
            credit = 0.0
            if mapping["debit"] is not None and mapping["debit"] < len(row):
                d = parse_amount(row[mapping["debit"]])
                if d is not None:
                    debit = abs(d)
            if mapping["credit"] is not None and mapping["credit"] < len(row):
                c = parse_amount(row[mapping["credit"]])
                if c is not None:
                    credit = abs(c)
            txn["amount"] = credit - debit

        transactions.append(txn)

    return {
        "transactions": transactions,
        "columns": {k: v for k, v in mapping.items() if v is not None},
        "headers": headers,
    }


# ---------------------------------------------------------------------------
# /api/parse-csv
# ---------------------------------------------------------------------------

@app.post("/api/parse-csv")
async def parse_csv_endpoint(files: list[UploadFile] = File(...)):
    all_transactions = []
    column_mapping = {}
    headers = []

    for f in files:
        raw = await f.read()
        # Try UTF-8, fall back to latin-1
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError:
            content = raw.decode("latin-1")

        result = parse_csv_content(content)
        all_transactions.extend(result["transactions"])
        if not column_mapping and result["columns"]:
            column_mapping = result["columns"]
            headers = result["headers"]

    # Sort by date
    all_transactions.sort(key=lambda t: t["date"])

    return {
        "transactions": all_transactions,
        "count": len(all_transactions),
        "columns": column_mapping,
        "headers": headers,
    }


# ---------------------------------------------------------------------------
# Transaction summarisation for AI prompt
# ---------------------------------------------------------------------------

def summarise_transactions(transactions: list[dict]) -> dict:
    """Group transactions for efficient AI prompting."""
    monthly = defaultdict(lambda: {"income": 0.0, "spending": 0.0, "transactions": []})
    by_description = defaultdict(lambda: {"total": 0.0, "count": 0})

    for txn in transactions:
        month = txn["date"][:7] if len(txn["date"]) >= 7 else "unknown"
        amt = txn["amount"]

        if amt > 0:
            monthly[month]["income"] += amt
        else:
            monthly[month]["spending"] += abs(amt)

        monthly[month]["transactions"].append(txn)

        desc = txn["description"].upper().strip()
        by_description[desc]["total"] += amt
        by_description[desc]["count"] += 1

    # Top recurring outgoings (by frequency then total)
    outgoings = {k: v for k, v in by_description.items() if v["total"] < 0}
    sorted_outgoings = sorted(outgoings.items(), key=lambda x: x[1]["total"])

    monthly_summary = {}
    for month in sorted(monthly.keys()):
        m = monthly[month]
        monthly_summary[month] = {
            "income": round(m["income"], 2),
            "spending": round(m["spending"], 2),
            "net": round(m["income"] - m["spending"], 2),
        }

    return {
        "monthly_summary": monthly_summary,
        "top_outgoings": [
            {"description": k, "total": round(v["total"], 2), "count": v["count"]}
            for k, v in sorted_outgoings[:80]
        ],
        "total_transactions": len(transactions),
        "date_range": {
            "from": transactions[0]["date"] if transactions else "",
            "to": transactions[-1]["date"] if transactions else "",
        },
    }


# ---------------------------------------------------------------------------
# /api/analyse
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a UK personal finance analyst. You are direct, practical, and honest.

You will receive:
1. A summary of bank transactions (monthly totals + top recurring outgoings)
2. Personal details (age, income, assets, liabilities, children, expected changes)

Provide analysis as JSON with these keys:

{
  "categories": [
    {"name": "Housing", "monthly_avg": 1200.00, "annual": 14400.00, "pct_of_income": 28.5, "items": ["MORTGAGE PAYMENT: £1,000/mo", "COUNCIL TAX: £200/mo"]},
    ...
  ],
  "monthly_cashflow": {
    "avg_income": 3500.00,
    "avg_spending": 2800.00,
    "avg_surplus": 700.00,
    "savings_rate_pct": 20.0
  },
  "retirement_score": {
    "score": 7,
    "label": "On Track",
    "color": "green",
    "summary": "Brief 2-3 sentence assessment..."
  },
  "observations": [
    "Key insight 1...",
    "Key insight 2...",
    "Key insight 3..."
  ],
  "projections": "2-3 paragraph retirement projection based on current trajectory and stated expected changes...",
  "recommendations": [
    "Actionable recommendation 1...",
    "Actionable recommendation 2...",
    "Actionable recommendation 3..."
  ]
}

Rules:
- All amounts in GBP
- Categories should cover: Housing, Food & Groceries, Transport, Utilities, Subscriptions & Entertainment, Childcare & Education, Insurance, Personal & Health, Dining & Takeaways, Shopping, Transfers & Savings, Other
- Only include categories with actual spending
- retirement_score: 1-3 = "At Risk" (red), 4-6 = "Needs Attention" (amber), 7-8 = "On Track" (green), 9-10 = "Excellent" (green)
- Be realistic about retirement projections — factor in UK state pension age (currently 67, likely rising), inflation, investment growth assumptions
- If data is limited or unclear, say so honestly rather than fabricating precision
- Return ONLY valid JSON, no markdown fences, no preamble"""


@app.post("/api/analyse")
async def analyse(request: Request):
    if not ANTHROPIC_API_KEY:
        return JSONResponse(
            status_code=500,
            content={"error": "ANTHROPIC_API_KEY not configured"},
        )

    body = await request.json()
    transactions = body.get("transactions", [])
    personal = body.get("personal", {})

    if not transactions:
        return JSONResponse(status_code=400, content={"error": "No transactions provided"})

    summary = summarise_transactions(transactions)

    user_message = f"""## Transaction Summary

Date range: {summary['date_range']['from']} to {summary['date_range']['to']}
Total transactions: {summary['total_transactions']}

### Monthly Totals
{json.dumps(summary['monthly_summary'], indent=2)}

### Top Recurring Outgoings
{json.dumps(summary['top_outgoings'], indent=2)}

## Personal Details

Age: {personal.get('age', 'Not provided')}
Target retirement age: {personal.get('retirement_age', 'Not provided')}
Annual gross income: £{personal.get('annual_income', 'Not provided')}

### Assets
{json.dumps(personal.get('assets', []), indent=2)}

### Liabilities
{json.dumps(personal.get('liabilities', []), indent=2)}

### Children
{personal.get('children_info', 'None')}

### Expected Changes
{personal.get('expected_changes', 'None stated')}"""

    try:
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )

        text = response.content[0].text.strip()
        # Strip markdown fences if present
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)

        analysis = json.loads(text)
        return {"analysis": analysis}

    except json.JSONDecodeError:
        return JSONResponse(
            status_code=502,
            content={"error": "AI returned invalid JSON", "raw": text[:2000]},
        )
    except anthropic.APIError as e:
        return JSONResponse(
            status_code=502,
            content={"error": f"AI API error: {str(e)}"},
        )


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
