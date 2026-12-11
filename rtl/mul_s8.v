// mul_s8.v - signed 8x8 -> 16-bit multiplier (combinational).
// Kept as its own module so that synthesis can map it to one DSP slice
// (ECP5 MULT18X18D) or to LUTs, and so it can be unit tested on its own.
module mul_s8 (
    input  wire signed [7:0]  a,
    input  wire signed [7:0]  b,
    output wire signed [15:0] p
);
    assign p = a * b;   // -128*-128 = 16384 still fits in 16 signed bits
endmodule
