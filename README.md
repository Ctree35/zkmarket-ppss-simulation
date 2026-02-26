# ZK Market PPS/PPSS Simulation

This repository contains the simulation code used for the demand-burst experiment reported in Chapter 5 of the thesis.

## Files

- `simulate_pps_ppss.py`: main simulation script.
- `summary_example.csv`: example summary output used for thesis table reporting.

## Method

The script simulates repeated rounds under a demand-burst scenario and compares PPS vs PPSS on:

- mean utilization
- mean payout ratio
- mean operator margin
- mean eligible share

These metrics are aligned with `Table~\ref{tab:mech-single-scenario}` in the thesis.

## Example

```bash
python3 simulate_pps_ppss.py --rounds 2000 --miners 200 --seed 1
```

The script writes per-round and summary outputs under the selected output directory.
