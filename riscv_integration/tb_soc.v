// tb_soc.v - simulation harness for soc_top (memory + testbench MMIO).
//   +hex=<file>        program image ($readmemh, 32-bit words)
//   +maxcycles=<n>     timeout (default 400,000,000)
// MMIO as in the RISC-V project: 0x1000_0000 TOHOST, 0x1000_0004 PUTC,
// 0x1000_000C free-running cycle counter.
`timescale 1ns/1ps
module tb_soc;
    parameter P = 8;
    localparam MEM_WORDS = 65536;   // 256 KiB
    reg clk = 1'b0, rst = 1'b1;
    always #5 clk = ~clk;

    reg [31:0] mem [0:MEM_WORDS-1];
    wire [31:0] imem_addr, dmem_addr, dmem_wdata, acc_addr, acc_wdata;
    wire [3:0]  dmem_wstrb, acc_wstrb;
    wire        acc_req, acc_we, acc_irq, trap;
    reg         acc_rvalid = 1'b0;
    reg  [31:0] acc_rdata = 32'd0;
    reg  [31:0] cycle_ctr = 32'd0;
    always @(posedge clk) if (!rst) cycle_ctr <= cycle_ctr + 32'd1;

    wire [31:0] imem_rdata = mem[imem_addr[17:2]];
    wire [31:0] dmem_rdata = (dmem_addr[31:28] == 4'h0) ? mem[dmem_addr[17:2]] :
                             (dmem_addr == 32'h1000_000C) ? cycle_ctr : 32'd0;

    soc_top #(.P(P)) dut (
        .clk(clk), .rst(rst), .imem_addr(imem_addr), .imem_rdata(imem_rdata),
        .dmem_addr(dmem_addr), .dmem_wdata(dmem_wdata), .dmem_wstrb(dmem_wstrb), .dmem_rdata(dmem_rdata),
        .acc_req(acc_req), .acc_we(acc_we), .acc_addr(acc_addr), .acc_wdata(acc_wdata),
        .acc_wstrb(acc_wstrb), .acc_gnt(1'b1), .acc_rvalid(acc_rvalid), .acc_rdata(acc_rdata),
        .acc_irq(acc_irq), .trap(trap));

    reg done = 1'b0;
    reg [31:0] tohost = 32'd0;
    integer k, total = 0, maxcycles, acc_busy_cycles = 0;
    always @(posedge clk) if (!rst) begin
        total = total + 1;
        if (dut.u_acc.st_busy) acc_busy_cycles = acc_busy_cycles + 1;
        // core data port
        if (|dmem_wstrb) begin
            if (dmem_addr[31:28] == 4'h0) begin
                for (k = 0; k < 4; k = k + 1)
                    if (dmem_wstrb[k]) mem[dmem_addr[17:2]][8*k +: 8] <= dmem_wdata[8*k +: 8];
            end else if (dmem_addr == 32'h1000_0000) begin
                tohost <= dmem_wdata; done <= 1'b1;
            end else if (dmem_addr == 32'h1000_0004) begin
                $write("%c", dmem_wdata[7:0]);
            end
        end
        // accelerator port: synchronous read, 1-cycle latency, always granted
        acc_rvalid <= acc_req && !acc_we;
        if (acc_req && !acc_we) acc_rdata <= mem[acc_addr[17:2]];
        if (acc_req && acc_we)
            for (k = 0; k < 4; k = k + 1)
                if (acc_wstrb[k]) mem[acc_addr[17:2]][8*k +: 8] <= acc_wdata[8*k +: 8];
    end

    reg [1023:0] hexfile;
    initial begin
        if (!$value$plusargs("hex=%s", hexfile)) begin $display("usage: +hex=<file>"); $finish; end
        if (!$value$plusargs("maxcycles=%d", maxcycles)) maxcycles = 400000000;
        for (k = 0; k < MEM_WORDS; k = k + 1) mem[k] = 32'd0;
        $readmemh(hexfile, mem);
        repeat (3) @(posedge clk);
        @(negedge clk) rst = 1'b0;
        while (!done && !trap && total < maxcycles) @(posedge clk);
        repeat (2) @(posedge clk);
        if (done && tohost == 32'd1)  $display("RESULT PASS cycles=%0d acc_busy=%0d", total, acc_busy_cycles);
        else if (done)                $display("RESULT FAIL code=%0d cycles=%0d", tohost >> 1, total);
        else if (trap)                $display("RESULT TRAP pc=%08x", imem_addr);
        else                          $display("RESULT TIMEOUT cycles=%0d", total);
        $finish;
    end
endmodule
