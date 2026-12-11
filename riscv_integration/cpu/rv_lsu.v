// rv_lsu.v - helpers for byte/half/word loads and stores (aligned accesses)
module rv_store_align (
    input  wire [2:0]  funct3,
    input  wire [1:0]  addr_lo,
    input  wire [31:0] data,
    input  wire        en,
    output reg  [31:0] wdata,
    output reg  [3:0]  wstrb
);
    always @(*) begin
        case (funct3[1:0])
            2'b00: begin wdata = {4{data[7:0]}};  wstrb = 4'b0001 << addr_lo; end
            2'b01: begin wdata = {2{data[15:0]}}; wstrb = addr_lo[1] ? 4'b1100 : 4'b0011; end
            default: begin wdata = data;          wstrb = 4'b1111; end
        endcase
        if (!en) wstrb = 4'b0000;
    end
endmodule

module rv_load_extend (
    input  wire [2:0]  funct3,
    input  wire [1:0]  addr_lo,
    input  wire [31:0] rdata,
    output reg  [31:0] value
);
    wire [31:0] sh = rdata >> {addr_lo, 3'b000};
    always @(*) begin
        case (funct3)
            3'b000:  value = {{24{sh[7]}},  sh[7:0]};   // LB
            3'b001:  value = {{16{sh[15]}}, sh[15:0]};  // LH
            3'b100:  value = {24'd0, sh[7:0]};          // LBU
            3'b101:  value = {16'd0, sh[15:0]};         // LHU
            default: value = rdata;                     // LW
        endcase
    end
endmodule

module rv_branch_cmp (
    input  wire [2:0]  funct3,
    input  wire [31:0] a,
    input  wire [31:0] b,
    output reg         taken
);
    always @(*) begin
        case (funct3)
            3'b000: taken = (a == b);                    // BEQ
            3'b001: taken = (a != b);                    // BNE
            3'b100: taken = ($signed(a) <  $signed(b));  // BLT
            3'b101: taken = ($signed(a) >= $signed(b));  // BGE
            3'b110: taken = (a <  b);                    // BLTU
            3'b111: taken = (a >= b);                    // BGEU
            default: taken = 1'b0;
        endcase
    end
endmodule
