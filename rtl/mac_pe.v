// mac_pe.v - output-stationary multiply-accumulate processing element.
//
//   a_in  --> [reg] --> a_out     (activations travel left to right)
//   b_in  --> [reg] --> b_out     (weights travel top to bottom)
//   prod  <= a_in * b_in          (registered product: one pipeline stage)
//   acc   <= acc + prod           (ACC_W-bit two's-complement accumulator)
//
// Control (all synchronous, one cycle):
//   clr   : zero the operand, product and accumulator registers and the
//           overflow flag (start of a new output tile)
//   en    : advance the dataflow and accumulate
//   shift : drain - load acc from the PE below (acc_in), used to move a row
//           of finished results up and out of the top of the array
// `ovf` is sticky: it is set when a signed accumulation leaves the ACC_W
// range (two operands of equal sign giving a result of the other sign).
module mac_pe #(
    parameter ACC_W = 32
) (
    input  wire                    clk,
    input  wire                    clr,
    input  wire                    en,
    input  wire                    shift,
    input  wire signed [7:0]       a_in,
    input  wire signed [7:0]       b_in,
    input  wire        [ACC_W-1:0] acc_in,
    output reg  signed [7:0]       a_out,
    output reg  signed [7:0]       b_out,
    output reg         [ACC_W-1:0] acc,
    output reg                     ovf
);
    wire signed [15:0] p;
    mul_s8 u_mul (.a(a_in), .b(b_in), .p(p));

    reg  signed [15:0]      prod;
    wire        [ACC_W-1:0] prod_x = {{(ACC_W-16){prod[15]}}, prod};
    wire        [ACC_W-1:0] sum    = acc + prod_x;
    wire                    sum_ovf = (acc[ACC_W-1] == prod_x[ACC_W-1]) &&
                                      (sum[ACC_W-1] != acc[ACC_W-1]);

    always @(posedge clk) begin
        if (clr) begin
            a_out <= 8'sd0;
            b_out <= 8'sd0;
            prod  <= 16'sd0;
            acc   <= {ACC_W{1'b0}};
            ovf   <= 1'b0;
        end else if (shift) begin
            acc   <= acc_in;
        end else if (en) begin
            a_out <= a_in;
            b_out <= b_in;
            prod  <= p;
            acc   <= sum;
            ovf   <= ovf | sum_ovf;
        end
    end
endmodule
