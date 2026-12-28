# MachinePulse industrial sensory architecture

```mermaid
flowchart LR
    A[Raw sensor window] --> B[Modular sensory adapter]
    B --> C[Time features]
    B --> D[FFT bands]
    B --> E[Envelope spectrum]
    B --> F[Wavelet energy]
    C --> G[Fused representation]
    D --> G
    E --> G
    F --> G
    G --> H[Conventional classifier]
    G --> I[ANN baseline]
    G --> J[SNN population]
    G --> K[Anomaly/change-point model]
    H --> L[Fault evidence]
    I --> L
    J --> L
    K --> M[Degradation evidence]
    L --> N[Confidence/calibration gate]
    M --> N
    N --> O[MachinePulse diagnostics]
    O --> P[Safety-independent simulation recommendation]
```

## Physical boundary

Sensory and neural outputs never actuate real hardware in this repository.
The independent action and safety layers remain authoritative. Neural evidence
is shadow-only until cross-machine validation and confidence gates pass.
