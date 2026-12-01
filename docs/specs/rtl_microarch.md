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
- Target process: TSMC 5 nm (single process node, 3 GHz target)
- Functional verification and synthesis sanity on TSMC 5 nm flow
- Perf numbers from SystemC/roofline

## 4. Interfaces
- AXI4 (control + data), interrupts, debug (JTAG)
