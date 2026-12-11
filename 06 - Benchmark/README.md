# Benchmark

Studio della **riproducibilità** di un benchmark N-Body (complessità O(N²), compilato JIT con
Numba): lo stesso benchmark è stato eseguito sullo **stesso laptop** in due sessioni di misura
(10 e 11 ottobre), nelle stesse condizioni. Se il benchmark fosse riproducibile, i test non
dovrebbero trovare differenze tra le sessioni.

> In versioni precedenti le due sessioni erano chiamate `laptop` e `desktop`: in realtà sono
> entrambe misure dello stesso laptop. I file `desktop` erano la seconda sessione.

## Procedura

1. **Benchmark**: simulazione gravitazionale di N corpi per 5 step, kernel `@njit`
   parallelo; il JIT viene riscaldato prima della misura e ogni run è un processo separato
2. **Raccolta**: 31 run consecutive per ogni N e per ogni sessione, tempi in ms salvati in
   `benchmark_<session>_<N>.txt`
3. **Statistiche descrittive**: media, deviazione standard, errore standard, IC al 95% (t di
   Student), quartili
4. **Dimensione campionaria** per errori relativi del 5%, 2% e 1% sulla media, con il quantile
   t di Student (calcolo iterativo)
5. **Indipendenza delle run**: test di Mann-Kendall (τ tra indice della run e tempo) e
   autocorrelazione a ritardo 1
6. **Normalità**: test di Shapiro-Wilk
7. **Omoschedasticità**: test di Brown-Forsythe (Levene sulla mediana)
8. **Confronto**: Welch t-test e Wilcoxon rank-sum

| N | Media sessione 1 | Media sessione 2 | Differenza | Wilcoxon p |
|---|---|---|---|---|
| 10 000 | 210.84 ms | 205.45 ms | −2.55% | 1.93·10⁻⁵ |
| 100 000 | 23 407.46 ms | 24 443.98 ms | +4.43% | 1.69·10⁻⁷ |

Stessa macchina, ma differenza significativa: la variabilità **tra sessioni** supera di molto
quella dentro una sessione. Inoltre i tempi crescono durante la sessione (a N = 100 000,
sessione 2: τ = 0.70, p ≈ 10⁻⁹; autocorrelazione 0.78), con ogni probabilità per il
riscaldamento della CPU: le run consecutive non sono indipendenti.

## Struttura

```
.
├── pyproject.toml
├── src/benchmark/
│   ├── Nbody/nbody_simulator.py      kernel N-Body (Numba) e misura di una singola run
│   ├── Runner/benchmark_runner.py    esegue le 31 run per ogni N e salva i tempi
│   └── Analysis/analysis.py          statistiche, test e grafici di confronto
├── benchmark_<session1|session2>_<N>.txt  tempi misurati (N = 10000, 100000)
├── benchmark_session2_1000000.txt    una sola serie a N = 1 000 000 (non analizzata)
├── comparison_<N>.png                boxplot e medie con IC al 95%
├── run_order_<N>.png                 tempi in funzione dell'ordine delle run
└── llvmlite-0.45.1-...-x86_64.whl    wheel di llvmlite per macOS Intel
```

## Uso

```bash
poetry install

# Raccolta dati: una sessione per volta
poetry run python src/benchmark/Runner/benchmark_runner.py session1
# ... in un altro giorno
poetry run python src/benchmark/Runner/benchmark_runner.py session2

# Analisi (legge i file .txt dalla cartella corrente)
poetry run python src/benchmark/Analysis/analysis.py
```

## Note

- `benchmark_runner.py` trova `nbody_simulator.py` con un percorso relativo al proprio file
- Il runner e l'analisi usano N = 10000 e 100000
- Per l'analisi basta un ambiente con numpy, scipy, pandas, matplotlib e seaborn
  (Numba serve solo per eseguire il benchmark)
- Numba e llvmlite sono fissati a versioni compatibili con `numpy < 2.4`; su macOS Intel
  può servire installare il wheel di llvmlite incluso
