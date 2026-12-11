// tile_buffer.v - on-chip operand buffer for one P x K tile (input or
// weight buffer). P banks, one per array lane; bank r holds row r of the
// tile as K bytes packed into BUSB-byte words, so one bus beat from the DMA
// is one bank write. During compute all banks are read at the same k and the
// byte for k is selected, giving P bytes (one per lane) per cycle.
module tile_buffer #(
    parameter P    = 4,
    parameter BUSB = 4,       // bus width in bytes (power of two, >= 4)
    parameter KMAX = 1024     // longest supported reduction (multiple of BUSB)
) (
    input  wire                        clk,
    // write port (from the DMA)
    input  wire                        we,
    input  wire [((P>1)?$clog2(P):1)-1:0] wbank,
    input  wire [$clog2(KMAX/BUSB)-1:0] waddr,
    input  wire [BUSB*8-1:0]           wdata,
    // read port (compute): result for k appears one cycle after k is given
    input  wire [$clog2(KMAX)-1:0]     k,
    output wire [P*8-1:0]              rdata
);
    localparam LB = $clog2(BUSB);
    localparam DW = KMAX / BUSB;
    reg [((LB>0)?LB:1)-1:0] lane_q;
    always @(posedge clk) lane_q <= k[((LB>0)?LB:1)-1:0];

    genvar r;
    generate
        for (r = 0; r < P; r = r + 1) begin : g_bank
            wire [BUSB*8-1:0] word;
            bank_ram #(.WIDTH(BUSB*8), .DEPTH(DW)) u_ram (
                .clk(clk), .we(we && (wbank == r)), .waddr(waddr), .wdata(wdata),
                .raddr(k[$clog2(KMAX)-1:LB]), .rdata(word)
            );
            assign rdata[r*8 +: 8] = word[lane_q*8 +: 8];
        end
    endgenerate
endmodule
