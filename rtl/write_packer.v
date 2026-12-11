// write_packer.v - gathers a stream of int8 / int32 results into bus-width
// write beats with byte strobes. Consecutive results that fall into the same
// BUSB-aligned beat are merged; a beat is written when the next result falls
// elsewhere or when `flush` is asserted. `stall` tells the producer to hold
// its output (the memory port did not accept a write this cycle).
module write_packer #(
    parameter BUSB = 4
) (
    input  wire              clk,
    input  wire              rst,
    input  wire              in_valid,
    input  wire [31:0]       in_addr,     // byte address of the result
    input  wire [31:0]       in_data,
    input  wire              in_word,     // 1: 4-byte int32 result, 0: 1 byte
    input  wire              flush,       // write out any partial beat
    output wire              stall,
    output wire              empty,
    // memory write request
    output wire              mem_req,
    output wire [31:0]       mem_addr,
    output wire [BUSB*8-1:0] mem_wdata,
    output wire [BUSB-1:0]   mem_wstrb,
    input  wire              mem_gnt
);
    localparam LB = $clog2(BUSB);
    reg              pk_v;
    reg [31:0]       pk_addr;
    reg [BUSB*8-1:0] pk_data;
    reg [BUSB-1:0]   pk_strb;

    wire [31:0]      in_beat = {in_addr[31:LB], {LB{1'b0}}};
    wire [LB-1:0]    lane    = in_addr[LB-1:0];
    wire             same    = pk_v && (pk_addr == in_beat);
    wire             need_wr = pk_v && ((in_valid && !same) || flush);
    assign stall   = need_wr && !mem_gnt;
    assign empty   = !pk_v;
    assign mem_req = need_wr;
    assign mem_addr  = pk_addr;
    assign mem_wdata = pk_data;
    assign mem_wstrb = pk_strb;

    // place the incoming result in its byte lanes
    // (shift operands are zero-extended to the BUSB-wide result first)
    wire [BUSB*8-1:0] d32, d8;
    wire [BUSB-1:0]   s32, s8;
    generate if (BUSB == 4) begin : g_w4
        assign d32 = in_data;
        assign d8  = {24'd0, in_data[7:0]};
        assign s32 = 4'hF;
        assign s8  = 4'h1;
    end else begin : g_wn
        assign d32 = {{(BUSB*8-32){1'b0}}, in_data};
        assign d8  = {{(BUSB*8-8){1'b0}}, in_data[7:0]};
        assign s32 = {{(BUSB-4){1'b0}}, 4'hF};
        assign s8  = {{(BUSB-1){1'b0}}, 1'b1};
    end endgenerate
    wire [BUSB*8-1:0] in_d = (in_word ? d32 : d8) << (lane*8);
    wire [BUSB-1:0]   in_s = (in_word ? s32 : s8) << lane;
    wire [BUSB*8-1:0] in_m;   // byte mask of in_s
    genvar b;
    generate for (b = 0; b < BUSB; b = b + 1) begin : g_m
        assign in_m[b*8 +: 8] = {8{in_s[b]}};
    end endgenerate

    always @(posedge clk) begin
        if (rst) begin
            pk_v <= 1'b0;
        end else if (!stall) begin
            if (in_valid) begin
                if (same) begin
                    pk_data <= (pk_data & ~in_m) | in_d;
                    pk_strb <= pk_strb | in_s;
                end else begin
                    pk_addr <= in_beat;
                    pk_data <= in_d;
                    pk_strb <= in_s;
                end
                pk_v <= 1'b1;
            end else if (need_wr) begin
                pk_v <= 1'b0;          // flush accepted
            end
        end
    end
endmodule
