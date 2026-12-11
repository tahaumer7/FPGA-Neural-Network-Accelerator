// rv_regfile.v - 31 x 32-bit general purpose registers (x0 hard-wired to 0)
// Two asynchronous read ports, one synchronous write port.
// WRITE_FIRST=1 bypasses a same-cycle write to the read ports, which the
// 5-stage pipeline uses so WB and ID can share a cycle.
module rv_regfile #(
    parameter WRITE_FIRST = 0
) (
    input  wire        clk,
    input  wire [4:0]  ra1,
    input  wire [4:0]  ra2,
    output wire [31:0] rd1,
    output wire [31:0] rd2,
    input  wire        we,
    input  wire [4:0]  wa,
    input  wire [31:0] wd
);
    reg [31:0] regs [1:31];

    always @(posedge clk)
        if (we && wa != 5'd0)
            regs[wa] <= wd;

    wire byp1 = WRITE_FIRST && we && (wa != 5'd0) && (wa == ra1);
    wire byp2 = WRITE_FIRST && we && (wa != 5'd0) && (wa == ra2);

    assign rd1 = (ra1 == 5'd0) ? 32'd0 : byp1 ? wd : regs[ra1];
    assign rd2 = (ra2 == 5'd0) ? 32'd0 : byp2 ? wd : regs[ra2];

`ifndef SYNTHESIS
    integer i;
    initial for (i = 1; i < 32; i = i + 1) regs[i] = 32'd0;
`endif
endmodule
