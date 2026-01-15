#!/usr/bin/env python3
"""Generate synthetic Australian bank transaction data for training.

Creates realistic transaction descriptions in various Australian bank formats
(CBA, NAB, ANZ, Westpac styles) across different industries.
"""

import json
import random
from datetime import datetime, timedelta

# Australian vendors by category with realistic bank description patterns
VENDORS = {
    "office_supplies": [
        ("Officeworks", ["OFFICEWORKS", "OFFICEWORKS PTY", "OW DIRECT", "OFFICEWORKS SYDNEY", "OFFICEWORKS MELBOURNE"]),
        ("Staples", ["STAPLES AUSTRALIA", "STAPLES PTY LTD"]),
        ("Winc", ["WINC AUSTRALIA", "WINC PTY LTD"]),
        ("Amazon", ["AMZN MKTP AU", "AMAZON AU", "AMZN.COM.AU", "AMAZON PRIME AU"]),
        ("Kmart", ["KMART AUS", "KMART SYDNEY", "KMART MELBOURNE"]),
        ("Big W", ["BIG W", "BIGW ONLINE"]),
    ],
    "software_subscriptions": [
        ("Microsoft", ["MICROSOFT*365", "MSFT*AZURE", "MICROSOFT AUSTRALIA", "MS*OFFICE365"]),
        ("Google", ["GOOGLE*GSUITE", "GOOGLE CLOUD", "GOOGLE*WORKSPACE"]),
        ("Adobe", ["ADOBE*CREATIVE", "ADOBE SYSTEMS", "ADOBE*ACROBAT"]),
        ("Xero", ["XERO AUSTRALIA", "XERO*SUBSCRIPTION", "XERO LTD"]),
        ("MYOB", ["MYOB AUSTRALIA", "MYOB*SUB"]),
        ("Atlassian", ["ATLASSIAN", "ATLASSIAN PTY"]),
        ("Slack", ["SLACK TECHNOLOGIES", "SLACK*BUSINESS"]),
        ("Zoom", ["ZOOM.US", "ZOOM VIDEO"]),
        ("Canva", ["CANVA PTY LTD", "CANVA*PRO"]),
        ("Dropbox", ["DROPBOX*BUSINESS", "DROPBOX INC"]),
    ],
    "telephone": [
        ("Telstra", ["TELSTRA CORP", "TELSTRA*MOBILE", "TELSTRA BUSINESS", "TELSTRA PTY"]),
        ("Optus", ["OPTUS BILLING", "OPTUS MOBILE", "OPTUS BUSINESS"]),
        ("Vodafone", ["VODAFONE AU", "VODAFONE HUTCHISON"]),
        ("TPG", ["TPG TELECOM", "TPG INTERNET"]),
    ],
    "internet": [
        ("Telstra", ["TELSTRA NBN", "TELSTRA INTERNET"]),
        ("Optus", ["OPTUS NBN", "OPTUS BROADBAND"]),
        ("TPG", ["TPG TELECOM", "TPG NBN"]),
        ("Aussie Broadband", ["AUSSIE BROADBAND", "ABB NBN"]),
        ("iiNet", ["IINET LTD", "IINET NBN"]),
    ],
    "electricity": [
        ("AGL", ["AGL ENERGY", "AGL ELECTRICITY", "AGL SALES"]),
        ("Origin", ["ORIGIN ENERGY", "ORIGIN ELECTRICITY"]),
        ("Energy Australia", ["ENERGYAUST", "ENERGY AUSTRALIA"]),
        ("Red Energy", ["RED ENERGY"]),
    ],
    "gas": [
        ("AGL", ["AGL GAS", "AGL ENERGY GAS"]),
        ("Origin", ["ORIGIN GAS", "ORIGIN ENERGY"]),
    ],
    "water": [
        ("Sydney Water", ["SYDNEY WATER CORP", "SYDNEY WATER"]),
        ("Melbourne Water", ["MELBOURNE WATER", "CITY WEST WATER"]),
        ("SA Water", ["SA WATER CORP"]),
    ],
    "insurance": [
        ("QBE", ["QBE INSURANCE", "QBE AUSTRALIA"]),
        ("Allianz", ["ALLIANZ AUSTRALIA", "ALLIANZ INSURANCE"]),
        ("CGU", ["CGU INSURANCE", "CGU WORKERS"]),
        ("AAMI", ["AAMI INSURANCE"]),
        ("Suncorp", ["SUNCORP INSURANCE", "SUNCORP GIO"]),
    ],
    "rent": [
        ("Various", ["RENT PAYMENT", "COMMERCIAL RENT", "LEASE PAYMENT", "PROPERTY RENT"]),
    ],
    "advertising": [
        ("Google", ["GOOGLE ADS", "GOOGLE*ADS", "ADWORDS"]),
        ("Facebook", ["FB*ADS", "FACEBK*ADS", "META*ADVERTISING"]),
        ("LinkedIn", ["LINKEDIN ADS", "LINKEDIN*MARKETING"]),
        ("Yellow Pages", ["YELLOW PAGES", "SENSIS PTY"]),
    ],
    "motor_vehicle_fuel": [
        ("Shell", ["SHELL", "SHELL COLES EXPRESS", "SHELL SERVICE STN"]),
        ("BP", ["BP AUSTRALIA", "BP SERVICE", "BP 2GO"]),
        ("Caltex", ["CALTEX", "AMPOL", "CALTEX WOOLWORTHS"]),
        ("7-Eleven", ["7-ELEVEN FUEL", "7-ELEVEN SERVICE"]),
        ("United", ["UNITED PETROLEUM", "UNITED FUEL"]),
    ],
    "motor_vehicle_repairs": [
        ("Mechanics", ["ULTRATUNE", "MIDAS", "BRIDGESTONE", "GOODYEAR", "MYCAR"]),
        ("Various", ["AUTO REPAIRS", "CAR SERVICE", "MECHANIC"]),
    ],
    "motor_vehicle_rego": [
        ("State", ["SERVICE NSW", "VICROADS", "TMR QLD", "DEPT TRANSPORT"]),
    ],
    "travel_domestic": [
        ("Qantas", ["QANTAS AIRWAYS", "QANTAS.COM", "QF*"]),
        ("Virgin", ["VIRGIN AUSTRALIA", "VIRGIN.COM.AU", "VA*"]),
        ("Jetstar", ["JETSTAR AIRWAYS", "JETSTAR.COM"]),
        ("Rex", ["REX AIRLINES", "REGIONAL EXPRESS"]),
        ("Hotels", ["ACCOR HOTELS", "IHG HOTELS", "MARRIOTT", "QUEST APARTMENTS", "MERITON"]),
    ],
    "travel_international": [
        ("Airlines", ["EMIRATES", "SINGAPORE AIR", "CATHAY PACIFIC", "UNITED AIRLINES", "ETIHAD"]),
        ("Hotels", ["BOOKING.COM", "HOTELS.COM", "EXPEDIA"]),
    ],
    "travel_meals": [
        ("Restaurants", ["RESTAURANT", "CAFE", "BISTRO"]),
        ("Fast Food", ["MCDONALDS", "HUNGRY JACKS", "KFC", "SUBWAY"]),
    ],
    "travel_taxi_uber": [
        ("Uber", ["UBER*TRIP", "UBER BV", "UBER AUSTRALIA"]),
        ("Didi", ["DIDI AUSTRALIA", "DIDI*TRIP"]),
        ("Ola", ["OLA AUSTRALIA"]),
        ("13Cabs", ["13CABS", "SILVER SERVICE"]),
    ],
    "parking": [
        ("Wilson", ["WILSON PARKING", "WILSON PKG"]),
        ("Secure", ["SECURE PARKING"]),
        ("Various", ["PARKING", "CAR PARK", "CITY PARKING"]),
    ],
    "tolls": [
        ("Linkt", ["LINKT", "TRANSURBAN"]),
        ("E-Toll", ["E-TOLL", "ROAM"]),
    ],
    "bank_fees": [
        ("CBA", ["CBA MERCHANT FEE", "CBA ACCOUNT FEE", "COMMBANK FEE"]),
        ("NAB", ["NAB MERCHANT", "NAB ACCOUNT FEE", "NAB FEE"]),
        ("ANZ", ["ANZ MERCHANT FEE", "ANZ ACCOUNT FEE"]),
        ("Westpac", ["WESTPAC MERCHANT", "WESTPAC FEE"]),
        ("Various", ["MERCHANT FEE", "BANK FEE", "MONTHLY ACCOUNT FEE", "CARD FEE"]),
    ],
    "consulting_fees": [
        ("Various", ["CONSULTING", "CONSULTANT", "ADVISORY", "PROFESSIONAL SERVICES"]),
    ],
    "legal_fees": [
        ("Various", ["SOLICITOR", "LEGAL SERVICES", "LAW FIRM", "LAWYERS"]),
    ],
    "accounting_fees": [
        ("Various", ["ACCOUNTING", "ACCOUNTANT", "TAX AGENT", "BAS AGENT", "BOOKKEEPER"]),
    ],
    "cleaning": [
        ("Various", ["CLEANING SERVICES", "COMMERCIAL CLEAN", "OFFICE CLEAN"]),
    ],
    "postage": [
        ("Australia Post", ["AUSTRALIA POST", "AUSPOST", "POST OFFICE"]),
        ("Couriers", ["STARTRACK", "TOLL PRIORITY", "TNT EXPRESS", "DHL EXPRESS", "FEDEX"]),
    ],
    "staff_amenities": [
        ("Various", ["WOOLWORTHS", "COLES", "ALDI", "IGA"]),
        ("Coffee", ["NESPRESSO", "LAVAZZA", "CAMPOS COFFEE"]),
    ],
    "entertainment": [
        ("Restaurants", ["RESTAURANT", "DINING", "BISTRO", "BAR", "HOSPITALITY"]),
    ],
    "subscriptions": [
        ("Various", ["MEMBERSHIP", "SUBSCRIPTION", "ANNUAL FEE"]),
        ("Industry", ["CPA AUSTRALIA", "CA ANZ", "MEMBERSHIP RENEWAL"]),
    ],
    "wages_salaries": [
        ("Payroll", ["SALARY", "WAGES", "PAYROLL", "PAY RUN"]),
    ],
    "superannuation": [
        ("Funds", ["AUSTRALIAN SUPER", "REST SUPER", "HOSTPLUS", "CBUS SUPER", "HESTA"]),
        ("Clearing", ["SUPERANNUATION", "SUPER PAYMENT", "SUPER CLEARING"]),
    ],
    "gst_payment": [
        ("ATO", ["ATO IAS", "ATO BAS", "ATO GST"]),
    ],
    "payg_payment": [
        ("ATO", ["ATO PAYG", "ATO IAS PAYG"]),
    ],
    "loan_repayment": [
        ("Banks", ["LOAN REPAYMENT", "BUSINESS LOAN", "EQUIPMENT FINANCE"]),
    ],
    "interest_expense": [
        ("Banks", ["INTEREST CHARGE", "LOAN INTEREST", "OVERDRAFT INTEREST"]),
    ],
    "owner_drawings": [
        ("Personal", ["DRAWINGS", "OWNER WITHDRAWAL", "PERSONAL"]),
    ],
    "transfer_between_accounts": [
        ("Internal", ["TRANSFER", "TFR", "INTERNAL TRANSFER", "SWEEP"]),
    ],
    "inventory_purchases": [
        ("Wholesale", ["WHOLESALE", "SUPPLIER", "STOCK PURCHASE", "INVENTORY"]),
        ("Bunnings", ["BUNNINGS", "BUNNINGS WAREHOUSE"]),
    ],
    "computer_equipment": [
        ("JB HiFi", ["JB HI-FI", "JBHIFI", "JB HIFI COMMERCIAL"]),
        ("Harvey Norman", ["HARVEY NORMAN", "HARVEY NORMAN COM"]),
        ("Apple", ["APPLE STORE", "APPLE.COM/AU"]),
        ("Dell", ["DELL AUSTRALIA", "DELL TECHNOLOGIES"]),
    ],
    "equipment_purchase": [
        ("Various", ["EQUIPMENT", "MACHINERY", "TOOLS"]),
    ],
}

# Tax treatment by category
TAX_CODES = {
    "office_supplies": "GST",
    "software_subscriptions": "GST",
    "telephone": "GST",
    "internet": "GST",
    "electricity": "GST",
    "gas": "GST",
    "water": "GST",
    "insurance": "GST",
    "rent": "GST_FREE",  # Commercial rent can be GST or GST-free
    "advertising": "GST",
    "motor_vehicle_fuel": "GST",
    "motor_vehicle_repairs": "GST",
    "motor_vehicle_rego": "GST_FREE",
    "motor_vehicle_insurance": "GST",
    "travel_domestic": "GST",
    "travel_international": "GST_FREE",
    "travel_meals": "GST",
    "travel_taxi_uber": "GST",
    "parking": "GST",
    "tolls": "GST",
    "bank_fees": "INPUT_TAXED",
    "consulting_fees": "GST",
    "legal_fees": "GST",
    "accounting_fees": "GST",
    "cleaning": "GST",
    "postage": "GST",
    "staff_amenities": "GST",
    "entertainment": "GST",
    "subscriptions": "GST",
    "wages_salaries": "NO_TAX",
    "superannuation": "NO_TAX",
    "gst_payment": "NO_TAX",
    "payg_payment": "NO_TAX",
    "loan_repayment": "NO_TAX",
    "interest_expense": "INPUT_TAXED",
    "owner_drawings": "NO_TAX",
    "transfer_between_accounts": "NO_TAX",
    "inventory_purchases": "GST",
    "computer_equipment": "CAP",
    "equipment_purchase": "CAP",
    "furniture": "CAP",
    "printing": "GST",
    "repairs_maintenance": "GST",
    "staff_training": "GST",
}


def generate_bank_description(category: str) -> tuple[str, str, str]:
    """Generate a realistic bank transaction description.
    Returns (description, vendor_name, bank_style)
    """
    if category not in VENDORS:
        return f"MISC {category.upper()}", "Unknown", "generic"

    vendors = VENDORS[category]
    vendor_name, patterns = random.choice(vendors)
    base_pattern = random.choice(patterns)

    # Add bank-style variations
    bank_style = random.choice(["cba", "nab", "anz", "westpac", "generic"])

    if bank_style == "cba":
        # CBA style: often includes dates, reference numbers
        ref = f"{random.randint(1000, 9999)}"
        description = random.choice([
            f"{base_pattern} {ref}",
            f"EFTPOS {base_pattern}",
            f"VISA PURCHASE {base_pattern}",
            f"DIRECT DEBIT {base_pattern}",
            f"{base_pattern} SYDNEY NSW",
            f"{base_pattern} MELBOURNE VIC",
        ])
    elif bank_style == "nab":
        # NAB style: location codes, merchant IDs
        description = random.choice([
            f"{base_pattern} AU",
            f"VISA DEBIT {base_pattern}",
            f"{base_pattern} AUSTRALIA",
            f"DD {base_pattern}",
            f"{base_pattern} PTY LTD",
        ])
    elif bank_style == "anz":
        # ANZ style: card numbers, dates
        card = f"*{random.randint(1000, 9999)}"
        description = random.choice([
            f"{base_pattern} CARD {card}",
            f"VISA {base_pattern}",
            f"{base_pattern} AU AUS",
            f"{base_pattern} EFTPOS",
        ])
    elif bank_style == "westpac":
        # Westpac style: reference prefixes
        description = random.choice([
            f"WBC {base_pattern}",
            f"{base_pattern} PAYMENT",
            f"EFTPOS {base_pattern} AU",
            f"{base_pattern} DEBIT",
        ])
    else:
        description = base_pattern

    # Add random suffixes sometimes
    if random.random() < 0.3:
        description += f" {random.choice(['AU', 'AUS', 'NSW', 'VIC', 'QLD'])}"

    return description, vendor_name, bank_style


def generate_amount(category: str) -> float:
    """Generate a realistic amount for a transaction category."""
    ranges = {
        "office_supplies": (15, 500),
        "software_subscriptions": (10, 500),
        "telephone": (50, 300),
        "internet": (60, 150),
        "electricity": (100, 2000),
        "gas": (50, 500),
        "water": (50, 400),
        "insurance": (200, 5000),
        "rent": (1000, 15000),
        "advertising": (50, 5000),
        "motor_vehicle_fuel": (40, 200),
        "motor_vehicle_repairs": (100, 2000),
        "motor_vehicle_rego": (300, 1500),
        "motor_vehicle_insurance": (500, 2000),
        "travel_domestic": (100, 2000),
        "travel_international": (500, 5000),
        "travel_meals": (15, 150),
        "travel_taxi_uber": (10, 100),
        "parking": (5, 50),
        "tolls": (3, 30),
        "bank_fees": (5, 200),
        "consulting_fees": (500, 10000),
        "legal_fees": (500, 15000),
        "accounting_fees": (300, 5000),
        "cleaning": (100, 1000),
        "postage": (10, 200),
        "staff_amenities": (20, 300),
        "entertainment": (50, 500),
        "subscriptions": (50, 500),
        "wages_salaries": (2000, 15000),
        "superannuation": (200, 3000),
        "gst_payment": (1000, 50000),
        "payg_payment": (500, 20000),
        "loan_repayment": (500, 10000),
        "interest_expense": (50, 2000),
        "owner_drawings": (500, 10000),
        "transfer_between_accounts": (1000, 50000),
        "inventory_purchases": (200, 20000),
        "computer_equipment": (500, 5000),
        "equipment_purchase": (1000, 50000),
    }

    min_amt, max_amt = ranges.get(category, (50, 1000))
    amount = round(random.uniform(min_amt, max_amt), 2)
    return amount


def generate_training_example(category: str) -> dict:
    """Generate a single training example."""
    description, vendor, _ = generate_bank_description(category)
    amount = generate_amount(category)
    tax_code = TAX_CODES.get(category, "GST")

    # Format as chat messages
    user_content = f"{description} ${amount:.2f}"
    assistant_content = json.dumps({
        "category": category,
        "vendor": vendor,
        "tax_code": tax_code
    })

    return {
        "messages": [
            {"role": "system", "content": "Categorize this Australian bank transaction. Return JSON with category, vendor, and tax_code."},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content}
        ]
    }


def generate_dataset(num_examples: int = 5000) -> list[dict]:
    """Generate a balanced dataset across all categories."""
    categories = list(VENDORS.keys())
    examples = []

    # Calculate examples per category (with some randomness)
    base_per_category = num_examples // len(categories)

    for category in categories:
        # Add some variation in category frequency
        count = base_per_category + random.randint(-20, 20)
        count = max(50, count)  # Minimum 50 per category

        for _ in range(count):
            examples.append(generate_training_example(category))

    random.shuffle(examples)
    return examples[:num_examples]


def generate_csv_samples() -> str:
    """Generate sample CSV output like real bank exports."""
    lines = ["Date,Description,Debit,Credit,Balance"]

    categories = list(VENDORS.keys())
    balance = 50000.0

    for i in range(50):
        date = (datetime.now() - timedelta(days=random.randint(1, 90))).strftime("%d/%m/%Y")
        category = random.choice(categories)
        description, vendor, _ = generate_bank_description(category)
        amount = generate_amount(category)

        # Most are debits (expenses)
        if random.random() < 0.9:
            balance -= amount
            lines.append(f"{date},{description},{amount:.2f},,{balance:.2f}")
        else:
            balance += amount
            lines.append(f"{date},{description},,{amount:.2f},{balance:.2f}")

    return "\n".join(lines)


if __name__ == "__main__":
    print("Generating training dataset...")

    # Generate training data
    dataset = generate_dataset(5000)

    # Save to JSONL
    output_file = "transaction_training_data.jsonl"
    with open(output_file, "w") as f:
        for example in dataset:
            f.write(json.dumps(example) + "\n")

    print(f"Generated {len(dataset)} training examples → {output_file}")

    # Show sample
    print("\n--- Sample Training Examples ---")
    for ex in dataset[:5]:
        print(f"Input:  {ex['messages'][1]['content']}")
        print(f"Output: {ex['messages'][2]['content']}")
        print()

    # Generate sample CSV
    print("\n--- Sample Bank CSV Export ---")
    csv_sample = generate_csv_samples()
    print(csv_sample[:1000])
