# Custom BPE Tokenizer (Hexagonal Architecture)

This project implements a **custom Byte Pair Encoding (BPE) tokenizer** trained
on the **WikiText-2** dataset (`Salesforce/wikitext`) using a clean,
testable design based on **Hexagonal Architecture** (a.k.a. Ports and Adapters).

The tokenizer is intended for downstream language modeling tasks where a
domain-specific, English-focused subword vocabulary is required.

## Project Structure

```text
src/
  domain/               # Core BPE entities and algorithm (pure, framework-free)
    entities/           # Vocabulary, merge rules, etc.
    services/           # BPE algorithm and tokenization logic

  application/          # Use cases and orchestration
    ports/              # Inbound/outbound ports (interfaces)
      inbound.py        # How drivers (CLI, API) call the app
      outbound.py       # How the app talks to datasets/storage
    services/           # Application services (e.g. BPE training service)

  infrastructure/       # Adapters to external systems
    cli/                # Command-line entrypoints (e.g. train_bpe.py)
    adapters/           # Dataset + persistence implementations

tests/                  # Test suite split by layer
  domain/
  application/
  infrastructure/
  test_placeholder.py   # Simple smoke test
```

## Layers and Responsibilities

- **Domain (`src/domain`)**
  - Pure BPE algorithm and entities
  - No dependencies on external libraries or I/O

- **Application (`src/application`)**
  - Coordinates domain logic and ports
  - Defines inbound ports (use cases) and outbound ports (dataset, storage)
  - Contains services such as `BPETrainingService`

- **Infrastructure (`src/infrastructure`)**
  - Implements outbound ports (e.g. WikiText-2 adapter, filesystem repository)
  - Provides inbound drivers such as a CLI (`train_bpe.py`)

## Getting Started

1. **Install dependencies**

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Run the test suite**

   ```bash
   pytest
   ```

3. **Train the tokenizer**

   ```bash
   python -m src.infrastructure.cli.train_bpe --vocab-size 30000 --output-dir output/tokenizer
   ```

4. **Save and reuse (Hugging Face–compatible)**

   The tokenizer is saved as `tokenizer.json` in the output directory. This
   format is compatible with the Hugging Face `tokenizers` library and with
   `transformers.PreTrainedTokenizerFast.from_pretrained(tokenizer_dir)`.

   To reload and run encode/decode:

   ```bash
   python -m src.infrastructure.cli.run_tokenizer --tokenizer-dir output/tokenizer "Your text here."
   ```

   Omit the text argument to use a default sample sentence.

## Next Steps

- Flesh out the domain entities and BPE algorithm
- Implement the outbound adapters for WikiText-2 and filesystem storage
- Implement the training workflow in `BPETrainingService`
- Connect the CLI to the application service and adapters

