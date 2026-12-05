# NeuroSPICE-Inspired Five-Stage Ring Oscillator

This is an educational, LTspice-coupled Physics-Informed Neural Network (PINN) project for a five-stage CMOS ring oscillator. It is inspired by NeuroSPICE methodology and does **not** claim to reproduce the complete NeuroSPICE research paper.

## Project files

- `mosfet.py`: simplified NMOS and PMOS equations
- `inverter.py`: five inverter-stage current equations
- `ring_oscillator.py`: circuit configuration
- `physics.py`: KCL residual calculation
- `loss.py`: physics and initial-condition losses
- `model.py`: PyTorch neural network
- `train.py`: PINN training
- `predict.py`: waveform prediction and plots
- `validate.py`: residual and initial-condition validation
- `frequency_analysis.py`: period and frequency calculations
- `compare_ltspice.py`: LTspice/PINN comparison
- `Ring_Oscillator_stage_5.asc`: supplied LTspice schematic
- `outputs/ltspice_waveforms.db`: exported 27°C LTspice waveform data
- `outputs/neurospice_model.pt`: trained neural surrogate checkpoint
- `outputs/ltspice_comparison.png`: five-node overlay plot
- `outputs/ltspice_nodes_comparison.png`: separate overlays for all five nodes

## Important assumptions

- Supply voltage: 1.8 V
- Illustrative load capacitance: 10 fF per node
- Simplified long-channel MOSFET equations
- No interconnect, parasitic, or detailed BSIM3 effects in Python
- LTspice is the reference simulator for this student project
- Training uses LTspice waveforms plus a weak residual penalty from the simplified Python circuit equations. The LTspice-measured period is used as a time-feature scale; output waveforms are learned by the neural network, not inserted as fixed sine waves.
- The paper's unavailable topology and parameters are not claimed here

## Setup

```powershell
cd C:\Users\USER\OneDrive\Desktop\NeuroSpice_Ring_Oscillator
py -m pip install -r requirements.txt
```

## Run

```powershell
py train.py --epochs 2500 --learning-rate 0.001
py predict.py
py validate.py
py frequency_analysis.py
py compare_ltspice.py --db outputs\ltspice_waveforms.db
```

Training, prediction, and validation use CUDA automatically when an NVIDIA GPU
and CUDA-enabled PyTorch are available; otherwise they run on the CPU. Use
`--device cpu` to force CPU execution or `--device cuda` to require CUDA (the
command reports an error if CUDA is unavailable). For example:

```powershell
py train.py --device cuda
py predict.py --device cuda
py validate.py --device cuda
```

Check CUDA availability in the active Python environment with
`py -c "import torch; print(torch.cuda.is_available())"`.

## LTspice workflow

The bundled database was exported from the LTspice transient run at 27°C. The circuit node mapping is:

| PINN output | LTspice node | Circuit role |
|---|---|---|
| V1 | `V(in2)` | Stage 1 output |
| V2 | `V(n002)` | Stage 2 output |
| V3 | `V(n003)` | Stage 3 output |
| V4 | `V(n004)` | Stage 4 output |
| V5 | `V(n001)` | Stage 5 output |

The single-panel plot follows the supplied example by comparing Gate and Drain for Stage 1. In the provided LTspice netlist, Stage 1 gate is `V(n001)` (V5) and its drain/output is `V(in2)` (V1). The plot keeps the real ring-oscillator units and timescale: volts and nanoseconds. The separate five-panel plot compares every oscillator node.

To refresh the reference data, open and simulate `Ring_Oscillator_stage_5.asc` in LTspice, export those five node traces for the 27°C temperature step to `outputs\ltspice_waveforms.db`, then rerun training and comparison.

The comparison reports in-sample errors because the same LTspice transient is used to train the model. A separate LTspice run or temperature step should be held out for an independent generalization test.

To compare without retraining:

```powershell
py compare_ltspice.py --db outputs\ltspice_waveforms.db
```
