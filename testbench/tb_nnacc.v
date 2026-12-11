// tb_nnacc.v - system-level testbench for nnacc_top (Icarus and Verilator).
//
// A behavioural memory serves the accelerator's master port with
//   * random back-pressure: mem_gnt is low with probability STALL_PCT %
//   * random in-order read latency of 1..MAXLAT cycles
// The testbench loads a memory image and a list of jobs (register values),
// runs every job through the register interface, and writes
//   * the final memory image          (+memout=<file>)
//   * status + performance counters   (+perf=<file>, one line per job)
//
//   +mem=<file>    $readmemh image, BUSB-byte words, address 0 upwards
//   +jobs=<file>   $readmemh 32-bit words: njobs, then 12 words per job:
//                  A W BIAS OUT M N K AS WS OS QUANT CTRL
//   +seed=<n>      random seed for stalls / latency
//   +vcd=<file>    dump waveforms (view with GTKWave)
`timescale 1ns/1ps
`include "nnacc_regs.vh"

module tb_nnacc;
    parameter P         = 4;
    parameter BUSB      = 4;
    parameter KMAX      = 1024;
    parameter ACC_W     = 32;
    parameter STALL_PCT = 0;
    parameter MAXLAT    = 1;
    parameter MEM_BYTES = 1 << 20;
    localparam WORDS = MEM_BYTES / BUSB;
    localparam LB    = $clog2(BUSB);

    reg clk = 1'b0, rst = 1'b1;
    always #5 clk = ~clk;

    reg              cfg_sel = 1'b0, cfg_we = 1'b0;
    reg  [7:0]       cfg_addr = 8'd0;
    reg  [31:0]      cfg_wdata = 32'd0;
    wire [31:0]      cfg_rdata;
    wire             irq;
    wire             mem_req, mem_we;
    wire [31:0]      mem_addr;
    wire [BUSB*8-1:0] mem_wdata;
    wire [BUSB-1:0]  mem_wstrb;
    reg              mem_gnt = 1'b1;
    reg              mem_rvalid = 1'b0;
    reg  [BUSB*8-1:0] mem_rdata = {BUSB*8{1'b0}};

    nnacc_top #(.P(P), .BUSB(BUSB), .KMAX(KMAX), .ACC_W(ACC_W)) dut (
        .clk(clk), .rst(rst),
        .cfg_sel(cfg_sel), .cfg_we(cfg_we), .cfg_addr(cfg_addr), .cfg_wdata(cfg_wdata),
        .cfg_rdata(cfg_rdata), .irq(irq),
        .mem_req(mem_req), .mem_we(mem_we), .mem_addr(mem_addr), .mem_wdata(mem_wdata),
        .mem_wstrb(mem_wstrb), .mem_gnt(mem_gnt), .mem_rvalid(mem_rvalid), .mem_rdata(mem_rdata));

    // ---------------- memory model ----------------
    reg [BUSB*8-1:0] mem [0:WORDS-1];
    integer seed = 1;
    integer now = 0;
    // in-order read response queue
    reg [BUSB*8-1:0] q_data [0:255];
    integer          q_time [0:255];
    integer q_head = 0, q_tail = 0, last_ready = 0, lat, rdy, b;

    always @(posedge clk) begin
        now <= now + 1;
        if (mem_req && mem_gnt) begin
            if (mem_addr[LB-1:0] != 0) begin
                $display("FATAL: unaligned bus address %h", mem_addr); $finish;
            end
            if (mem_addr >= MEM_BYTES) begin
                $display("FATAL: bus address out of range %h", mem_addr); $finish;
            end
            if (mem_we) begin
                for (b = 0; b < BUSB; b = b + 1)
                    if (mem_wstrb[b]) mem[mem_addr >> LB][b*8 +: 8] <= mem_wdata[b*8 +: 8];
            end else begin
                lat = (MAXLAT > 1) ? 1 + ($unsigned($random(seed)) % MAXLAT) : 1;
                // rvalid is driven from the edge `rdy`: latency 1 = the next cycle
                rdy = now + lat - 1;
                if (q_head != q_tail && rdy <= last_ready) rdy = last_ready + 1;
                last_ready = rdy;
                q_data[q_tail % 256] = mem[mem_addr >> LB];
                q_time[q_tail % 256] = rdy;
                q_tail = q_tail + 1;
            end
        end
        // response for the oldest read whose time has come
        if (q_head != q_tail && q_time[q_head % 256] <= now) begin
            mem_rvalid <= 1'b1;
            mem_rdata  <= q_data[q_head % 256];
            q_head = q_head + 1;
        end else begin
            mem_rvalid <= 1'b0;
            mem_rdata  <= {BUSB*8{1'bx}};
        end
        // back-pressure for the next cycle
        if (STALL_PCT > 0) mem_gnt <= (($unsigned($random(seed)) % 100) >= STALL_PCT);
    end

    // ---------------- register access tasks ----------------
    task wr(input [7:0] a, input [31:0] d);
        begin
            @(negedge clk); cfg_sel = 1'b1; cfg_we = 1'b1; cfg_addr = a; cfg_wdata = d;
            @(negedge clk); cfg_sel = 1'b0; cfg_we = 1'b0;
        end
    endtask
    task rd(input [7:0] a, output [31:0] d);
        begin
            @(negedge clk); cfg_sel = 1'b1; cfg_we = 1'b0; cfg_addr = a; #1 d = cfg_rdata;
            cfg_sel = 1'b0;
        end
    endtask

    // ---------------- job runner ----------------
    reg [31:0] jobs [0:65535];
    reg [1023:0] memfile, jobfile, outfile, perffile;
    integer pf, j, njobs, base, cyc;
    reg [31:0] st, v0, v1, v2, v3, v4, v5, v6;

    initial begin
        if (!$value$plusargs("seed=%d", seed)) seed = 1;
        if ($value$plusargs("vcd=%s", outfile)) begin $dumpfile(outfile); $dumpvars(0, tb_nnacc); end
        if (!$value$plusargs("mem=%s", memfile))   begin $display("need +mem"); $finish; end
        if (!$value$plusargs("jobs=%s", jobfile))  begin $display("need +jobs"); $finish; end
        if (!$value$plusargs("memout=%s", outfile)) outfile = "mem_out.hex";
        if (!$value$plusargs("perf=%s", perffile))  perffile = "perf.txt";
        $readmemh(memfile, mem);
        $readmemh(jobfile, jobs);
        pf = $fopen(perffile, "w");
        repeat (4) @(posedge clk);
        rst = 1'b0;
        // reset values and INFO register
        rd(`NNACC_STATUS, st);
        if (st !== 32'd0) begin $display("FAIL: STATUS after reset = %h", st); $finish; end
        rd(`NNACC_INFO, st);
        if (st[7:0] != P || st[15:8] != BUSB) begin $display("FAIL: INFO = %h", st); $finish; end
        njobs = jobs[0];
        for (j = 0; j < njobs; j = j + 1) begin
            base = 1 + 12 * j;
            wr(`NNACC_A_ADDR,     jobs[base + 0]);
            wr(`NNACC_W_ADDR,     jobs[base + 1]);
            wr(`NNACC_BIAS_ADDR,  jobs[base + 2]);
            wr(`NNACC_OUT_ADDR,   jobs[base + 3]);
            wr(`NNACC_DIM_M,      jobs[base + 4]);
            wr(`NNACC_DIM_N,      jobs[base + 5]);
            wr(`NNACC_DIM_K,      jobs[base + 6]);
            wr(`NNACC_A_STRIDE,   jobs[base + 7]);
            wr(`NNACC_W_STRIDE,   jobs[base + 8]);
            wr(`NNACC_OUT_STRIDE, jobs[base + 9]);
            wr(`NNACC_QUANT,      jobs[base + 10]);
            wr(`NNACC_CTRL,       jobs[base + 11] | 32'd1);   // + START
            rd(`NNACC_STATUS, st);
            if (!st[0] && !st[1]) begin $display("FAIL: job %0d did not start", j); $finish; end
            // a write while busy must be ignored
            if (st[0]) begin
                wr(`NNACC_DIM_K, 32'hDEAD);
                rd(`NNACC_DIM_K, v0);
                if (v0 != jobs[base + 6]) begin $display("FAIL: register written while busy"); $finish; end
            end
            cyc = 0;
            while (!st[1]) begin
                rd(`NNACC_STATUS, st);
                cyc = cyc + 1;
                if (cyc > 50000000) begin $display("FAIL: job %0d timeout", j); $finish; end
            end
            if (irq !== jobs[base + 11][5]) begin $display("FAIL: irq = %b", irq); $finish; end
            rd(`NNACC_CYC_TOTAL, v0); rd(`NNACC_CYC_LOAD, v1); rd(`NNACC_CYC_COMPUTE, v2);
            rd(`NNACC_CYC_DRAIN, v3); rd(`NNACC_RD_BEATS, v4); rd(`NNACC_WR_BEATS, v5);
            rd(`NNACC_TILES, v6);
            $fwrite(pf, "%0d %0d %0d %0d %0d %0d %0d %0d %0d\n", j, st, v0, v1, v2, v3, v4, v5, v6);
        end
        $fclose(pf);
        $writememh(outfile, mem);
        $display("TB_DONE %0d jobs", njobs);
        $finish;
    end
endmodule
