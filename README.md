# Zeta converter: switched simulation and closed-loop control

9-18 V in, 12 V / 24 W out, 100 kHz. Run: `pip install numpy matplotlib`, then `python zeta.py` (about 30 s).

## The idea
- The output can be above or below the input: Vo/Vin = D/(1-D) in CCM. D < 0.5 bucks, D > 0.5 boosts.
- At light load the diode current iL1+iL2 reaches zero (DCM), and the gain becomes D/sqrt(K), with K = 2·(L1||L2)/(R·T).
- PI alone is slow (about 50 Hz crossover), so when Vin jumps the output jumps too. Feedforward computes D0 = Vref/(Vref+Vin) straight away and PI only corrects the small remaining error.

## Results
| Check | Result |
|---|---|
| CCM and DCM gain against theory (ideal parts) | within 0.3% |
| Phase margin / gain margin, worst corner | 94 deg / 12.2 dB |
| 9 V to 18 V input step, peak deviation | 0.74 V (PI only: 16.3 V) |
| 50-100% load step, peak deviation | 0.49 V |

## Limits
Simulation only. The 94-96% efficiency covers conduction losses only; switching and core losses are not modelled. Feedforward assumes an ideal, instant Vin measurement.

## Plots
![Closed-loop response](closed_loop.png)
![CCM and DCM inductor currents](ccm_dcm.png)
