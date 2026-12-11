// skew_buffer.v - triangular delay line: lane i is delayed by i cycles.
// Lane 0 passes straight through. Uses P*(P-1)/2 byte registers.
module skew_buffer #(
    parameter P = 4
) (
    input  wire           clk,
    input  wire           clr,
    input  wire           en,
    input  wire [P*8-1:0] din,
    output wire [P*8-1:0] dout
);
    genvar i, d;
    generate
        for (i = 0; i < P; i = i + 1) begin : g_lane
            if (i == 0) begin : g_pass
                assign dout[7:0] = din[7:0];
            end else begin : g_dly
                reg [7:0] r [0:i-1];
                always @(posedge clk)
                    if (clr)     r[0] <= 8'd0;
                    else if (en) r[0] <= din[i*8 +: 8];
                for (d = 1; d < i; d = d + 1) begin : g_stage
                    always @(posedge clk)
                        if (clr)     r[d] <= 8'd0;
                        else if (en) r[d] <= r[d-1];
                end
                assign dout[i*8 +: 8] = r[i-1];
            end
        end
    endgenerate
endmodule
