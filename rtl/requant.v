// requant.v - 5-stage pipelined requantization + activation unit.
//
//   stage 1:  register acc, bias                    (input register)
//   stage 2:  s = acc + bias                        (33-bit, exact)
//   stage 3:  ph = s[32:16] * M,  pl = s[15:0] * M  (two 17x17 DSP products)
//   stage 4:  p = (ph << 16) + pl                   (= s * M, 50-bit exact)
//   stage 5:  q = p + 2^(S-1)          (S > 0)      rounding constant (round half up)
//   stage 6:  r = q >>> S                           arithmetic shift
//   stage 7:  y = sat8(r), then ReLU (max(y,0)) if enabled
//   RAW32 mode: y = sat32(s), for layers whose int32 output is wanted
//   (e.g. the logits of the last layer).
// M, S, relu and raw32 are configuration values that stay constant during a
// job, so the rounding constant is precomputed in a register. `ce` freezes
// the whole pipeline (back-pressure from the memory port).
// Bit-accurate model: python/nnacc/fixedpoint.py:requant.
module requant #(
    parameter ACC_W = 32
) (
    input  wire             clk,
    input  wire             rst,
    input  wire             ce,
    input  wire             in_valid,
    input  wire [ACC_W-1:0] acc,
    input  wire [31:0]      bias,
    input  wire [31:0]      in_tag,     // carried alongside (output address)
    input  wire [15:0]      m,
    input  wire [5:0]       s,
    input  wire             relu,
    input  wire             raw32,
    output reg              out_valid,
    output reg  [31:0]      out_data,   // int8 sign-extended, or int32
    output reg  [31:0]      out_tag,
    output wire             busy        // a result is still in flight
);
    localparam ST = 6;                    // internal stages; output register makes 7
    reg [ST-1:0]  v;
    reg [31:0]    t   [1:ST];
    reg [31:0]    w32 [2:ST-1];           // saturated int32 (RAW32) result

    reg [ACC_W-1:0]   a0;
    reg [31:0]        b0;
    reg signed [32:0] s1;
    reg signed [33:0] ph;                 // s[32:16] * M  (17-bit signed x 17-bit)
    reg        [31:0] pl;                 // s[15:0]  * M  (unsigned 16 x 16)
    reg signed [49:0] p2;
    reg signed [51:0] q3;
    reg signed [51:0] r4;
    reg signed [51:0] rnd;                // 2^(S-1), or 0 when S == 0

    wire signed [32:0] acc_x  = {{(33-ACC_W){a0[ACC_W-1]}}, a0};
    wire signed [32:0] bias_x = {b0[31], b0};
    wire signed [32:0] sum1   = acc_x + bias_x;
    wire        [31:0] sat32  = (s1 > 33'sd2147483647)  ? 32'h7FFF_FFFF :
                                (s1 < -33'sd2147483648) ? 32'h8000_0000 : s1[31:0];
    wire signed [7:0]  sat8   = (r4 > 52'sd127)  ? 8'sd127 :
                                (r4 < -52'sd128) ? -8'sd128 : r4[7:0];
    wire signed [7:0]  act8   = (relu && sat8[7]) ? 8'sd0 : sat8;

    assign busy = (|v) | out_valid;

    integer i;
    always @(posedge clk) begin
        rnd <= (s == 6'd0) ? 52'sd0 : (52'sd1 <<< (s - 6'd1));
        if (rst) begin
            v <= {ST{1'b0}};
            out_valid <= 1'b0;
        end else if (ce) begin
            v <= {v[ST-2:0], in_valid};
            a0 <= acc;  b0 <= bias;         t[1] <= in_tag;
            s1 <= sum1;
            ph <= $signed(s1[32:16]) * $signed({1'b0, m});
            pl <= s1[15:0] * m;             w32[2] <= sat32;
            p2 <= {ph, 16'd0} + {18'd0, pl};
            q3 <= {{2{p2[49]}}, p2} + rnd;
            r4 <= q3 >>> s;
            for (i = 2; i <= ST; i = i + 1) t[i] <= t[i-1];
            for (i = 3; i <= ST - 1; i = i + 1) w32[i] <= w32[i-1];
            out_valid <= v[ST-1];
            out_data  <= raw32 ? w32[ST-1] : {{24{act8[7]}}, act8};
            out_tag   <= t[ST];
        end
    end
endmodule
