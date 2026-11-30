# RTL Microarchitecture Specification

## 1. Reuse
- CVA6 core (submodule in rtl/cpu/)
- Open AXI4 IP (interconnect)
- Custom: systolic PEs, HBF controller, HBM4 controller glue

## 2. Module hierarchy
- rtl/top/soc_top
- rtl/cpu/cva6_wrapper
- rtl/accel/systolic/{pe,array,controller}
- rtl/mem/hbf_ctrl
- rtl/interconnect/{noc,axi_bridge}

## 3. Dev target
- SKY130 PDK for functional RTL + synthesis sanity
- 5 nm perf numbers from SystemC/roofline, not SKY130

## 4. Interfaces
- AXI4 (control + data), interrupts, debug (JTAG)
EOF