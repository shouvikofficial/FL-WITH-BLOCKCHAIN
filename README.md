![Federated Learning with Blockchain](docs/cover.svg)

# Federated Learning with Blockchain

A distributed federated-learning system with a blockchain layer, a server API, real training clients, and a web dashboard.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)

## Overview

This research project by Shouvik Dhali combines federated learning — training a shared model across distributed clients without pooling their raw data — with a blockchain component for recording and verifying the training process. It is structured as a runnable distributed system rather than a single notebook: a server side exposes an API, separate client programs join training, and a dashboard with templates and static assets presents the system's state.

A dedicated `README_DISTRIBUTED.md` in the repository documents the distributed setup in more detail.

## Key Features

- **Server API for federated rounds** — `fl_server_api.py` provides the server-side interface clients connect to.
- **Real distributed clients** — `real_client.py` and an interactive variant (`real_client_interactive.py`) let separate machines/processes participate in training; a lighter `client_requirements.txt` covers client-side dependencies.
- **Blockchain module** — a dedicated `blockchain/` package, exercised by `test_blockchain.py`.
- **Web dashboard** — `dashboard/`, `templates/`, and `static/` provide the browser-facing interface, with `app.py` as a web entry point.
- **Security and evaluation packages** — separate `security/` and `evaluation/` modules, plus log-checking test scripts (`test_logs.py`, `test_logs_2.py`).
- **Sample data included** — `data/` and `NewData.xlsx` are provided with the repository.

## Tech Stack

- **Language:** Python
- **Layout:** server (`server/`, `fl_server_api.py`), clients (`client/`, `real_client.py`), blockchain (`blockchain/`), dashboard (`dashboard/`, `templates/`, `static/`), security and evaluation modules
- **Web/API:** Flask with Gunicorn
- **ML:** scikit-learn, XGBoost, imbalanced-learn, pandas/NumPy/SciPy, joblib
- **Explainability & plots:** SHAP, LIME, Matplotlib, Seaborn
- **Blockchain:** Web3.py (`web3`)
- **Dependencies:** listed in `requirements.txt` (server/full) and `client_requirements.txt` (client-only)

## Project Structure

```text
FL-WITH-BLOCKCHAIN/
├── blockchain/                  # Blockchain implementation
├── client/                      # Client-side code
├── dashboard/                   # Dashboard code
├── data/                        # Data files
├── evaluation/                  # Evaluation logic
├── security/                    # Security mechanisms
├── server/                      # Server-side code
├── static/                      # Dashboard static assets
├── templates/                   # Dashboard templates
├── app.py                       # Web application entry point
├── fl_server_api.py             # Federated-learning server API
├── real_client.py               # Distributed training client
├── real_client_interactive.py   # Interactive client variant
├── run.py                       # Runner script
├── README_DISTRIBUTED.md        # Distributed-setup notes
├── requirements.txt
└── client_requirements.txt
```

## Getting Started

```bash
git clone https://github.com/shouvikofficial/FL-WITH-BLOCKCHAIN.git
cd FL-WITH-BLOCKCHAIN
pip install -r requirements.txt
```

For a machine that only participates as a training client, install the lighter client dependencies instead:

```bash
pip install -r client_requirements.txt
```

Then follow `README_DISTRIBUTED.md` for the distributed run order — the server API (`fl_server_api.py`) and the clients (`real_client.py`) are separate processes, and `run.py` / `app.py` serve as local entry points.

## Related Projects

This is one of three related federated-learning/blockchain research repositories: see also [lightweight-dag-fl-framework](https://github.com/shouvikofficial/lightweight-dag-fl-framework) and [FederatedFL_Blockchain](https://github.com/shouvikofficial/FederatedFL_Blockchain).

## Author

**Shouvik Dhali** — CSE graduate, research & development

- GitHub: https://github.com/shouvikofficial
- Portfolio: https://shouvikdhali.vercel.app/
- LinkedIn: https://www.linkedin.com/in/mehshouvik420
