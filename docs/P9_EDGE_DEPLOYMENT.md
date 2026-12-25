# P9 edge deployment

Separates acquisition, signal preprocessing, inference, storage and UI.
Recommended profiles:

- Raspberry Pi/Linux host for full pipeline.
- STM32/ESP32 acquisition with host inference.
- FPGA accelerates fixed-point signal/event kernels later.

No energy or real-hardware claim is made.
