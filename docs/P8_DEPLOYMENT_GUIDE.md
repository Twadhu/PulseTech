# P8 deployment profiles

## Simulation profile

- Python host;
- SQLite storage;
- deterministic replay;
- existing Studio;
- no external sensor hardware.

## Lightweight edge profile

- Raspberry Pi or low-cost Linux SBC;
- one or more serial/CAN/Modbus/MQTT sources;
- SQLite local storage;
- host-side signal processing;
- optional NeuroCore shadow process.

## MCU profile

- STM32 or ESP32 acquisition interface;
- fixed sample windows;
- lightweight health checks;
- send normalized observations to a host/Pi;
- no direct actuation authority.

## FPGA/future profile

- independent FFT/envelope/sparse-event core;
- host-resident equipment registry;
- fixed-point replay before hardware claims;
- no field deployment claim without measured latency and power.
