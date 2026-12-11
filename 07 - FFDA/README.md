# FFDA

Field Failure Data Analysis sui log di errore di un cluster HPC (architettura Mercury):
coalescenza temporale degli eventi, tempi al guasto, reliability empirica, fit
parametrico e stima del MTTF.

Il log `mercury_syslog.log` è **sintetico**: lo genera `generate_sample_syslog` (200 000
episodi, tempi tra episodi da una miscela di esponenziali 0.4 × media 1000 s + 0.6 × media
10 000 s, burst di 50–250 messaggi a 0.01–1.5 s). Serve a verificare la pipeline, perché il
modello vero è noto.

## Procedura

1. **Ingestione e filtraggio**: i messaggi syslog vengono classificati in 6 categorie
   (DEV, MEM, I-O, NET, PRO, OTH) e salvati come `<timestamp> <nodo> <categoria> <messaggio>`;
   l'analisi legge solo i timestamp (29 899 411 righe)
2. **Sensitività della CWIN** (1 … 800 s): gomito netto a 2 s → **CWIN = 5 s**
   (199 579 tuple su 200 000 episodi; con 200 s l'8.4% dei guasti verrebbe fuso)
3. **Tupling** e **TTF**: tempi tra l'inizio di tuple consecutive
4. **Reliability empirica** R(t) = P(TTF > t)
5. **Fit** esponenziale, iper-esponenziale e Weibull (con vincoli), R², SSE e KS dei TTF
   contro F(t) = 1 − R(t)
6. **MTTF**: integrazione numerica della reliability stimata

| Modello | R² | SSE | KS D | MTTF |
|---|---|---|---|---|
| Esponenziale | 0.9623 | 627.0 | 0.116 | 5166 s |
| **Iper-esponenziale** | **0.9984** | **27.5** | **0.037** | **6649 s (1.85 h)** |
| Weibull | 0.9910 | 150.1 | 0.066 | 6524 s |

Iper-esponenziale stimato: 0.430·e^(−t/1338 s) + 0.570·e^(−t/10 653 s), vicino al modello
vero. Il KS rifiuta tutti i modelli (N ≈ 200 000 e TTF che includono la durata dei burst).

## Struttura

```
.
├── pyproject.toml
├── main.py                           pipeline completa
├── src/ffda/
│   ├── DataModels/datamodels.py      LogEntry, CoalescedTuple
│   ├── Monitor/monitor.py            LogFilterEngine (classificazione), monitor su file e syslog UDP
│   ├── Logger/
│   │   ├── baselogger.py             parser astratto con filtri per categoria/nodo
│   │   └── mercurylogger.py          parser del formato Mercury
│   ├── ColescenceEngine/colescence.py  tupling, inter-arrivi, analisi di sensitività
│   └── Reliability/
│       ├── reliability.py            reliability empirica, fit dei modelli, MTTF
│       └── visualizer.py             grafici di sensitività e di fit
├── mercury_syslog.log                log degli errori
├── plot_sensitivity.png              numero di tuple in funzione della CWIN
└── plot_reliability_fit.png          reliability empirica e fit iper-esponenziale
```

## Uso

```bash
poetry install
poetry run python main.py
```

Se `mercury_syslog.log` non esiste, `main.py` ne genera uno sintetico (200 000 episodi
di burst di errori con TTF iper-esponenziali); altrimenti usa quello presente.

## Note

- I grafici vengono salvati come `plot_sensitivity.png` e `plot_reliability_fit.png`,
  anche se `main.py` stampa `cwin_sensitivity.png` / `reliability_fit.png`
- `mercury_syslog.log` è escluso da git (`*.log` in `.gitignore`)
- Oltre al monitor su file (`FileTailMonitor`), è disponibile `SyslogServerMonitor`, che
  riceve syslog via UDP sulla porta 5140
