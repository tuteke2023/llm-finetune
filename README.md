# Fine-Tuning Projects for Local LLM

This repository contains two fine-tuning projects built to run on Ollama with a local RTX 4090 GPU.

## Project 1: Personal Assistant (Function Calling)

Fine-tuned Qwen 2.5 3B to convert natural language into structured JSON function calls for calendar and email management.

**Model:** `personal-assistant` in Ollama

**Example:**
```
Input:  "Schedule a meeting with John tomorrow at 2pm"
Output: {"function": "create_event", "parameters": {"title": "Team Meeting with John", "date": "tomorrow", "time": "2pm", "attendee": "john"}}
```

**Files:**
- `generate_data.py` - Generates 320 training examples for calendar/email functions
- `train.py` - Fine-tuning script using PEFT + TRL
- `export.py` - Export to GGUF format
- `assistant.py` - Orchestrator demo showing function execution
- `Modelfile` - Ollama configuration

**Supported Functions:**
- `create_event` - Create calendar events
- `get_events` - Get calendar events for a date
- `delete_event` - Delete calendar events
- `send_email` - Send emails
- `get_emails` - Get inbox emails
- `search_emails` - Search emails

---

## Project 2: Transaction Categorizer (Accounting)

Fine-tuned Qwen 2.5 3B to categorize Australian bank transactions with vendor extraction and GST tax code assignment. Includes client-specific GL code mapping.

**Model:** `transaction-categorizer` in Ollama

**Example:**
```
Input:  "OFFICEWORKS SYDNEY $89.50"
Output: {"category": "office_supplies", "vendor": "Officeworks", "tax_code": "GST"}
```

**Files:**
- `categories.json` - 40+ standard Australian accounting categories
- `generate_transactions.py` - Generates 5000 synthetic AU bank transactions
- `train_transactions.py` - Fine-tuning script
- `export_transactions.py` - Export to GGUF format
- `categorizer.py` - Full categorization service with client GL mapping
- `Modelfile.transactions` - Ollama configuration
- `clients/` - Sample client configurations

**Features:**
- Recognizes major Australian vendors (Officeworks, Qantas, Shell, Telstra, etc.)
- Correct GST treatment (GST, GST_FREE, INPUT_TAXED, CAP, NO_TAX)
- Client-specific GL code mapping via JSON config
- Custom rules for client-specific overrides

**Sample Clients:**
- `acme_construction` - Construction company (6-XXXX GL codes)
- `smith_consulting` - Professional services (6XXX GL codes)
- `oceanic_retail` - Retail business (XXX GL codes)

---

## Training Results

| Model | Training Time | Final Loss | Accuracy | Dataset Size |
|-------|--------------|------------|----------|--------------|
| personal-assistant | 79.5 sec | 0.18 | 95.4% | 320 examples |
| transaction-categorizer | 11 min | 0.37 | 89.4% | 5000 examples |

---

## Hardware

- **GPU:** NVIDIA GeForce RTX 4090 (24GB VRAM)
- **Platform:** Ubuntu Linux
- **Inference:** Ollama

---

## Quick Start

```bash
# Activate environment
cd /home/teke/Projects/omen_linux/finetune
source venv/bin/activate

# Test personal assistant
ollama run personal-assistant "Schedule lunch with Sarah tomorrow"

# Test transaction categorizer
ollama run transaction-categorizer "QANTAS AIRWAYS $450.00"

# Run interactive demos
python3 assistant.py           # Personal assistant demo
python3 categorizer.py         # Transaction categorizer demo
```

---

## Training Your Own

```bash
# Generate training data
python3 generate_data.py              # For personal assistant
python3 generate_transactions.py      # For transaction categorizer

# Train
python3 train.py                      # Personal assistant
python3 train_transactions.py         # Transaction categorizer

# Export to Ollama
python3 export.py
ollama create personal-assistant -f Modelfile

python3 export_transactions.py
ollama create transaction-categorizer -f Modelfile.transactions
```

---

## Session Summary

This project was built during a Claude Code session covering:

1. **Service Dashboard** - Built a web dashboard showing system services on port 8080
2. **Ollama Installation** - Installed Ollama 0.13.5 with NVIDIA GPU support
3. **Personal Assistant Fine-Tuning** - Learned LoRA fine-tuning with function calling
4. **Transaction Categorizer** - Built a practical accounting use case with:
   - Australian bank transaction formats (CBA, NAB, ANZ, Westpac styles)
   - GST tax code handling
   - Multi-client GL code mapping

**Key Learnings:**
- LoRA/PEFT for efficient fine-tuning (only ~1% of parameters trained)
- 4-bit quantization with BitsAndBytesConfig
- TRL SFTTrainer for supervised fine-tuning
- GGUF conversion for Ollama deployment
- Client configuration pattern for multi-tenant accounting systems
