// soc_top.v - RV32I 5-stage pipelined core + INT8 systolic accelerator.
//
// The accelerator is a memory-mapped peripheral and a bus master:
//   * its registers sit at 0x2000_0000 on the core's data port
//   * its DMA port reaches the same unified RAM through a second port
//     (dual-port RAM, as FPGA block RAM provides), so it never stalls the
//     core and needs no arbiter
//
// Address map (data side)
//   0x0000_0000 - 0x0003_FFFF  RAM (in the testbench, 256 KiB)
//   0x1000_0000 - 0x1000_000F  testbench MMIO (TOHOST, PUTC, STATS, CYCLE)
//   0x2000_0000 - 0x2000_00FF  accelerator registers (rtl/nnacc_regs.vh)
//
// The core (rtl from github.com/tahaumer7/RISCV-RV32I-CPU) has no interrupt
// support, so firmware polls STATUS; the accelerator's irq is exported only.
module soc_top #(
    parameter P    = 8,
    parameter KMAX = 1024
) (
    input  wire        clk,
    input  wire        rst,
    // core instruction port
    output wire [31:0] imem_addr,
    input  wire [31:0] imem_rdata,
    // core data port to RAM / testbench MMIO (combinational read)
    output wire [31:0] dmem_addr,
    output wire [31:0] dmem_wdata,
    output wire [3:0]  dmem_wstrb,
    input  wire [31:0] dmem_rdata,
    // accelerator DMA port (32-bit, request/grant, in-order read data)
    output wire        acc_req,
    output wire        acc_we,
    output wire [31:0] acc_addr,
    output wire [31:0] acc_wdata,
    output wire [3:0]  acc_wstrb,
    input  wire        acc_gnt,
    input  wire        acc_rvalid,
    input  wire [31:0] acc_rdata,
    output wire        acc_irq,
    output wire        trap
);
    wire [31:0] core_dmem_addr, core_dmem_wdata, core_dmem_rdata;
    wire [3:0]  core_dmem_wstrb;
    wire        core_dmem_rd;
    wire [31:0] rvfi_pc, rvfi_insn, rvfi_rd_wdata, rvfi_mem_addr, rvfi_mem_wdata;
    wire [4:0]  rvfi_rd;
    wire [3:0]  rvfi_mem_wmask;
    wire        rvfi_valid;

    rv32i_pipe #(.BP(2), .BTB_BITS(4), .PHT_BITS(6)) u_cpu (   // small bimodal: best perf/area in the CPU study
        .clk(clk), .rst(rst),
        .imem_addr(imem_addr), .imem_rdata(imem_rdata),
        .dmem_addr(core_dmem_addr), .dmem_wdata(core_dmem_wdata), .dmem_wstrb(core_dmem_wstrb),
        .dmem_rd(core_dmem_rd), .dmem_rdata(core_dmem_rdata), .trap(trap),
        .rvfi_valid(rvfi_valid), .rvfi_pc(rvfi_pc), .rvfi_insn(rvfi_insn), .rvfi_rd(rvfi_rd),
        .rvfi_rd_wdata(rvfi_rd_wdata), .rvfi_mem_addr(rvfi_mem_addr),
        .rvfi_mem_wdata(rvfi_mem_wdata), .rvfi_mem_wmask(rvfi_mem_wmask));

    wire        sel_acc = (core_dmem_addr[31:28] == 4'h2);
    wire [31:0] cfg_rdata;
    nnacc_top #(.P(P), .BUSB(4), .KMAX(KMAX), .ACC_W(32)) u_acc (
        .clk(clk), .rst(rst),
        .cfg_sel(sel_acc), .cfg_we(sel_acc && (|core_dmem_wstrb)), .cfg_addr(core_dmem_addr[7:0]),
        .cfg_wdata(core_dmem_wdata), .cfg_rdata(cfg_rdata), .irq(acc_irq),
        .mem_req(acc_req), .mem_we(acc_we), .mem_addr(acc_addr), .mem_wdata(acc_wdata),
        .mem_wstrb(acc_wstrb), .mem_gnt(acc_gnt), .mem_rvalid(acc_rvalid), .mem_rdata(acc_rdata));

    assign dmem_addr       = core_dmem_addr;
    assign dmem_wdata      = core_dmem_wdata;
    assign dmem_wstrb      = sel_acc ? 4'b0000 : core_dmem_wstrb;
    assign core_dmem_rdata = sel_acc ? cfg_rdata : dmem_rdata;
endmodule
