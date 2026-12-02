| Model      |   Encoder parameters (millions) |   CPU latency per 12-lead ECG (ms) | Lead I only (ms)   | Input                         |
|:-----------|--------------------------------:|-----------------------------------:|:-------------------|:------------------------------|
| SEQUEL      |                             6.8 |                               17.5 | 4.9                | any lead subset, 100 Hz, 10 s |
| ECGFounder |                            30.8 |                               61.4 | –                  | 12 leads, 500 Hz, 10 s        |
| MERL       |                             3.9 |                               21.8 | –                  | 12 leads, 500 Hz, 10 s        |
| HuBERT-ECG |                            93.1 |                              284.3 | –                  | 12 leads, 100 Hz, 2 x 5 s     |