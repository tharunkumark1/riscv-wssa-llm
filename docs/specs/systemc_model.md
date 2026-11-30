# SystemC Model Specification

## 1. Fidelity
Cycle-approximate TLM (untimed functional + annotated timing)

## 2. Blocks
- CPU (CVA6): instruction throughput model
- WSSA: MAC throughput + tile latency
- HBF: bandwidth + latency model (1.6 TB/s, first-byte latency param)
- HBM4: bandwidth model (11 TB/s aggregate)
- NoC: latency/throughput

## 3. Outputs
- tok/s, ms/token, utilization per block, stall breakdown
- Validation against roofline analytical model

## 4. Implementation
- SystemC 2.3; C++17; located in sim/systemc/
EOF