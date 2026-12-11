// bank_ram.v - simple dual-port synchronous RAM (one write, one read port),
// written so that Yosys infers ECP5 block RAM (DP16KD) or LUT RAM.
module bank_ram #(
    parameter WIDTH = 32,
    parameter DEPTH = 256
) (
    input  wire                     clk,
    input  wire                     we,
    input  wire [$clog2(DEPTH)-1:0] waddr,
    input  wire [WIDTH-1:0]         wdata,
    input  wire [$clog2(DEPTH)-1:0] raddr,
    output reg  [WIDTH-1:0]         rdata
);
    reg [WIDTH-1:0] mem [0:DEPTH-1];
    always @(posedge clk) begin
        if (we) mem[waddr] <= wdata;
        rdata <= mem[raddr];
    end
endmodule
