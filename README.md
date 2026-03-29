# Mistral 7B Instruct (4-bit) — Runner minimale

Questo repository contiene script minimi per verificare la GPU e per caricare
un modello causal (es. `mistralai/Mistral-7B-Instruct-v0.2`) in quantizzazione
4-bit con `bitsandbytes`. L'obiettivo è fornire un setup che rende il modello deterministico e l'output riproducibile
## Contenuto
- `detect_gpu.py` — controlla versione di PyTorch, disponibilità CUDA e informazioni GPU.
- `main.py` — runner minimale che carica il modello in 4-bit e genera N risposte.
- `requirements.txt` — dipendenze Python (nota: `torch` è piattaforma-specifico).

## Requisiti
- NVIDIA GPU con driver aggiornati (consigliata installazione CUDA compatibile).
- Python 3.10+ (consigliato 3.10-3.12).
- Conda o venv (conda raccomandato su Windows).

> Nota: su Windows è comune usare WSL2/Ubuntu per compatibilità con `bitsandbytes`.

## Installazione (consigliata con conda)

Esempio per creare un ambiente e installare dipendenze:

```bash
conda create -n llm python=3.10 -y
conda activate llm
# Installare torch con la wheel CUDA appropriata per la tua GPU/driver.
# Esempio (sostituisci cu121 con la versione corretta):
pip install --upgrade --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
# Poi le altre dipendenze (transformers, bitsandbytes, ecc.)
pip install -r requirements.txt
```

Se preferisci `pip`/venv, crea un virtualenv e installa le stesse dipendenze.

## Esempio di utilizzo

Verifica GPU e CUDA:

```bash
python detect_gpu.py
```

Esegui il runner minimale (scaricherà i pesi la prima volta):

```bash
python main.py --model-id mistralai/Mistral-7B-Instruct-v0.2 --runs 20 --max-new-tokens 6
```

Output generati:
- `output.txt`: testo completo generato dal modello per ogni run.
- `numbers.txt`: prima occorrenza di un intero per ogni run (se presente).

## Suggerimenti e troubleshooting
- Se PyTorch non rileva CUDA: verifica i driver NVIDIA e che la versione del wheel
	`torch` sia compatibile con la tua versione CUDA.
- Se mancano risorse GPU: riduci `--max-new-tokens` o considera un modello più piccolo.
- Errori legati a `bitsandbytes` su Windows: prova WSL2/Ubuntu oppure un'istanza Linux.

## Linee guida per pubblicazione
- Rimuovi file sensibili (chiavi, token) prima del push.
- Aggiungi un `LICENSE` adatto (in questo repo abbiamo incluso MIT).
- Includi una `README.md` chiara con comandi di installazione e uso — vedi sopra.

## Contribuire
- Issue e PR sono benvenuti. Mantieni le modifiche piccole e focalizzate.

## Licenza
Questo repository è distribuito sotto licenza MIT — vedi `LICENSE`.
