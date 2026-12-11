// sync_fifo.v - small synchronous FIFO, first-word-fall-through
// (the head entry is visible on rdata whenever empty is low).
// `count` is registered, so an almost-full flag derived from it adds no
// combinational path from the consumer back to the producer.
module sync_fifo #(
    parameter WIDTH = 64,
    parameter DEPTH = 16       // power of two
) (
    input  wire                     clk,
    input  wire                     rst,
    input  wire                     push,
    input  wire [WIDTH-1:0]         wdata,
    input  wire                     pop,
    output wire [WIDTH-1:0]         rdata,
    output wire                     empty,
    output reg  [$clog2(DEPTH):0]   count
);
    localparam AW = $clog2(DEPTH);
    localparam [AW:0] ONE = 1, ZERO = 0;
    reg [WIDTH-1:0] mem [0:DEPTH-1];
    reg [AW-1:0]    wp, rp;
    wire do_pop  = pop && (count != 0);
    assign empty = (count == 0);
    assign rdata = mem[rp];
    always @(posedge clk) begin
        if (rst) begin
            wp <= {AW{1'b0}}; rp <= {AW{1'b0}}; count <= 0;
        end else begin
            if (push) begin mem[wp] <= wdata; wp <= wp + 1'b1; end
            if (do_pop) rp <= rp + 1'b1;
            count <= count + (push ? ONE : ZERO) - (do_pop ? ONE : ZERO);
        end
    end
endmodule
