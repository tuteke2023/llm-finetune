#!/usr/bin/env python3
"""Transaction Categorizer Service

Demonstrates the full pipeline:
1. Receive bank transaction
2. Call fine-tuned model for categorization
3. Apply client-specific GL code mapping
4. Return enriched transaction
"""

import json
import os
import re
import requests
from pathlib import Path

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "transaction-categorizer"
CLIENTS_DIR = Path(__file__).parent / "clients"


def load_client_config(client_id: str) -> dict:
    """Load client configuration from JSON file."""
    config_path = CLIENTS_DIR / client_id / "config.json"
    if not config_path.exists():
        raise ValueError(f"Client config not found: {config_path}")
    with open(config_path) as f:
        return json.load(f)


def call_model(transaction: str) -> dict:
    """Call the fine-tuned model via Ollama API."""
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": transaction,
            "stream": False,
        },
        timeout=30,
    )
    response.raise_for_status()

    # Parse JSON response
    result_text = response.json()["response"].strip()
    try:
        return json.loads(result_text)
    except json.JSONDecodeError:
        return {"error": "Failed to parse model response", "raw": result_text}


def apply_custom_rules(transaction: str, config: dict) -> dict | None:
    """Check if any custom rules match the transaction."""
    for rule in config.get("custom_rules", []):
        pattern = rule.get("pattern", "")
        if pattern.upper() in transaction.upper():
            return {
                "category": rule["category"],
                "override": rule.get("override", False)
            }
    return None


def categorize(transaction: str, client_id: str) -> dict:
    """
    Categorize a bank transaction for a specific client.

    Args:
        transaction: The bank transaction description (e.g., "AMZN MKTP AU $45.99")
        client_id: The client identifier (e.g., "acme_construction")

    Returns:
        dict with category, vendor, gl_code, tax_code
    """
    # Load client config
    try:
        config = load_client_config(client_id)
    except ValueError as e:
        return {"error": str(e)}

    # Check custom rules first
    rule_match = apply_custom_rules(transaction, config)

    # Call model for categorization
    model_result = call_model(transaction)

    if "error" in model_result:
        return model_result

    # Apply custom rule override if matched
    category = model_result.get("category", "general_expenses")
    if rule_match and rule_match.get("override"):
        category = rule_match["category"]

    # Map to client's GL code
    chart = config.get("chart_of_accounts", {})
    gl_code = chart.get(category, "9999")  # 9999 = unmapped

    # Apply tax overrides if any
    tax_code = model_result.get("tax_code", "GST")
    tax_overrides = config.get("tax_overrides", {})
    if category in tax_overrides:
        tax_code = tax_overrides[category]

    return {
        "transaction": transaction,
        "category": category,
        "vendor": model_result.get("vendor", "Unknown"),
        "gl_code": gl_code,
        "tax_code": tax_code,
        "client_id": client_id,
    }


def batch_categorize(transactions: list[str], client_id: str) -> list[dict]:
    """Categorize multiple transactions."""
    return [categorize(t, client_id) for t in transactions]


# Demo mode
def demo():
    """Interactive demo of the categorizer."""
    print("=" * 70)
    print("Transaction Categorizer Demo")
    print("=" * 70)

    # List available clients
    clients = [d.name for d in CLIENTS_DIR.iterdir() if d.is_dir()]
    print("\nAvailable clients:")
    for i, client in enumerate(clients, 1):
        config = load_client_config(client)
        print(f"  {i}. {client} ({config.get('client_name', 'Unknown')})")

    print("\nType 'quit' to exit, or enter transactions to categorize.")
    print("-" * 70)

    # Default to first client
    current_client = clients[0] if clients else None

    sample_transactions = [
        "OFFICEWORKS SYDNEY $89.50",
        "QANTAS AIRWAYS 081-1234567 $450.00",
        "SHELL COLES EXPRESS $85.20",
        "XERO*SUBSCRIPTION $50.00",
        "ATO BAS PAYMENT $12500.00",
        "BUNNINGS WAREHOUSE $234.50",
        "NAB MERCHANT FEE $45.00",
    ]

    while True:
        print(f"\nClient: {current_client}")
        user_input = input("Transaction: ").strip()

        if not user_input:
            continue

        if user_input.lower() == "quit":
            print("Goodbye!")
            break

        if user_input.lower() == "samples":
            print("\nSample transactions:")
            for t in sample_transactions:
                print(f"  {t}")
            continue

        if user_input.lower().startswith("client "):
            new_client = user_input.split(" ", 1)[1]
            if new_client in clients:
                current_client = new_client
                print(f"Switched to client: {current_client}")
            else:
                print(f"Unknown client: {new_client}")
            continue

        if current_client is None:
            print("No client configured. Create a client config first.")
            continue

        # Categorize the transaction
        print("\n[Processing...]")
        try:
            result = categorize(user_input, current_client)
            print(f"\nResult:")
            print(f"  Category:  {result.get('category')}")
            print(f"  Vendor:    {result.get('vendor')}")
            print(f"  GL Code:   {result.get('gl_code')}")
            print(f"  Tax Code:  {result.get('tax_code')}")
        except requests.exceptions.ConnectionError:
            print("\n[ERROR] Cannot connect to Ollama. Is it running?")
            print("Run: ollama serve")
        except Exception as e:
            print(f"\n[ERROR] {e}")


if __name__ == "__main__":
    demo()
