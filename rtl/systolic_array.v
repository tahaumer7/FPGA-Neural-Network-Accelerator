// systolic_array.v - P x P output-stationary systolic array of mac_pe.
//
// Row i of the array receives activation lane a_left[i]; column j receives
// weight lane b_top[j]. Both must already be skewed (lane i delayed by i
// cycles, see skew_buffer.v) so that A[i][k] and W[k][j] meet in PE(i,j).
// After the last product has been accumulated, PE(i,j) holds
//     C[i][j] = sum_k A[i][k] * W[k][j].
// Drain: acc_top exposes row 0; each `shift` moves every row up by one, so
// P shifts read the whole tile out through a P-wide port instead of a
// P*P-way multiplexer.
module systolic_array #(
    parameter P     = 4,
    parameter ACC_W = 32
) (
    input  wire               clk,
    input  wire               clr,
    input  wire               en,
    input  wire               shift,
    input  wire [P*8-1:0]     a_left,
    input  wire [P*8-1:0]     b_top,
    output wire [P*ACC_W-1:0] acc_top,
    output wire               ovf
);
    // a_h[i][j]: activation entering PE(i,j) from the left (j = P is unused)
    wire [7:0]       a_h   [0:P-1][0:P];
    wire [7:0]       b_v   [0:P][0:P-1];
    wire [ACC_W-1:0] acc_q [0:P][0:P-1];   // acc_q[P][*] = 0 fills from the bottom
    wire [P*P-1:0]   ovf_v;

    genvar i, j;
    generate
        for (i = 0; i < P; i = i + 1) begin : g_row
            assign a_h[i][0] = a_left[i*8 +: 8];
            for (j = 0; j < P; j = j + 1) begin : g_col
                if (i == 0) begin : g_top
                    assign b_v[0][j] = b_top[j*8 +: 8];
                end
                mac_pe #(.ACC_W(ACC_W)) u_pe (
                    .clk(clk), .clr(clr), .en(en), .shift(shift),
                    .a_in(a_h[i][j]), .b_in(b_v[i][j]), .acc_in(acc_q[i+1][j]),
                    .a_out(a_h[i][j+1]), .b_out(b_v[i+1][j]),
                    .acc(acc_q[i][j]), .ovf(ovf_v[i*P+j])
                );
            end
        end
        for (j = 0; j < P; j = j + 1) begin : g_out
            assign acc_q[P][j] = {ACC_W{1'b0}};
            assign acc_top[j*ACC_W +: ACC_W] = acc_q[0][j];
        end
    endgenerate
    assign ovf = |ovf_v;
endmodule
