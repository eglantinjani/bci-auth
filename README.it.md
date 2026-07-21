[English](README.md) | Italiano

# BCI Auth

Autenticazione degli utenti tramite segnali cerebrali: ogni utente viene riconosciuto dalla sua risposta P300 a stimoli sonori, registrata con il caschetto EEG g.tec Unicorn Hybrid Black.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![MNE](https://img.shields.io/badge/MNE-1F5FA6)
![pyRiemann](https://img.shields.io/badge/pyRiemann-555555)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Lab Streaming Layer](https://img.shields.io/badge/Lab%20Streaming%20Layer-555555)
![EEG](https://img.shields.io/badge/EEG-555555)

**Autori:** Eglantin Jani ([@eglantinjani](https://github.com/eglantinjani))

**Periodo:** giugno – luglio 2026

## Contesto

Progetto sviluppato per il corso **Engineering Intelligent Systems**.

## Demo

<p>
  <img src="docs/images/back.jpg" width="45%" alt="Caschetto Unicorn da dietro">
  <img src="docs/images/side.jpg" width="45%" alt="Caschetto Unicorn di lato">
</p>

![Media ERP dell'utente 1](plots/user1_erp.png)

![Distanze di Riemann e soglia dell'utente 1](plots/user1_distances.png)

## Funzionalità

- Paradigma oddball uditivo: bip standard a 1000 Hz e bip target rari a 2000 Hz
- Registrazione EEG dal caschetto g.tec Unicorn tramite Lab Streaming Layer, con marker sincronizzati
- Filtri passa-banda e notch, epoching e rigetto degli artefatti con MNE
- Filtro spaziale Xdawn su Cz, Pz e Oz e matrici di covarianza nello spazio di Riemann
- Una firma biometrica per utente e una soglia personale calibrata sulle sessioni di training
- Valutazione con FRR e FAR su tentativi genuini e di impostori
- Dataset pubblico Sosulski2019 convertito nello stesso formato a 8 canali

## Hardware

- Caschetto EEG g.tec Unicorn Hybrid Black: 8 canali (Fz, C3, Cz, C4, Pz, PO7, Oz, PO8) a 250 Hz
- Unicorn Suite con Unicorn LSL, per inviare l'EEG al codice
- Auricolari per i bip

## Risultati

7 utenti, 33 tentativi genuini e 198 di impostori: **FRR 9,09%** e **FAR 9,09%**.

## Dataset

Gli utenti 1–5 vengono dal dataset pubblico [Sosulski2019](https://moabb.neurotechx.com/docs/generated/moabb.datasets.Sosulski2019.html), un oddball uditivo scaricato con MOABB. Lo script converte le prime 60 sessioni di ogni soggetto negli 8 canali dell'Unicorn e ne salva 55 in `train/` e 5 in `test/`:

```
pip install moabb
python core/_0_sosulsky.py
```

Gli utenti 7 e 9 sono stati registrati con il caschetto Unicorn e non sono inclusi per privacy, come i modelli addestrati.

## Installazione

Requisiti: Python 3, e Unicorn Suite con Unicorn LSL per registrare nuove sessioni.

```
pip install -r reqs.txt
pip install moabb openpyxl
```

## Utilizzo

1. Scaricare Sosulski2019 in `train/` e `test/`: `python core/_0_sosulsky.py`
2. Registrare una sessione con il caschetto in `sessions/`: `python record_session.py`
3. Copiare le sessioni registrate in `train/` e `test/`: `python split.py`
4. Addestrare un modello per ogni utente e calcolare FRR e FAR: `python core/_5_evaluate.py`

## Versioni

| Branch | Contenuto |
|---|---|
| [`main`](../../tree/main) | Versione finale |
| [`exam`](../../tree/exam) | Versione presentata all'esame |

## Struttura

```
bci-auth/
├── core/
│   ├── _0_sosulsky.py        # download e conversione di Sosulski2019
│   ├── _1_recording.py       # registrazione EEG tramite LSL
│   ├── _2_preprocess.py      # filtri, epoche e rigetto degli artefatti
│   ├── _3_train.py           # Xdawn, firma di Riemann e soglia
│   ├── _4_test.py            # autenticazione di una sessione
│   └── _5_evaluate.py        # FRR e FAR su tutti gli utenti
├── stimuli/                  # bip, sequenza degli stimoli e marker LSL
├── docs/images/              # foto del caschetto
├── plots/                    # grafici ERP e delle distanze
├── record_session.py         # registrazione di una sessione
├── split.py                  # divisione in train e test delle sessioni registrate
├── script.py                 # ERP di una singola sessione
└── reqs.txt                  # dipendenze
```

## Licenza

MIT
