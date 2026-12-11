// rv32i_defs.vh - shared encodings for the RV32I cores
`ifndef RV32I_DEFS_VH
`define RV32I_DEFS_VH

// Major opcodes (inst[6:0])
`define OP_LUI     7'b0110111
`define OP_AUIPC   7'b0010111
`define OP_JAL     7'b1101111
`define OP_JALR    7'b1100111
`define OP_BRANCH  7'b1100011
`define OP_LOAD    7'b0000011
`define OP_STORE   7'b0100011
`define OP_IMM     7'b0010011
`define OP_REG     7'b0110011
`define OP_FENCE   7'b0001111
`define OP_SYSTEM  7'b1110011

// ALU operations
`define ALU_ADD   4'd0
`define ALU_SUB   4'd1
`define ALU_SLL   4'd2
`define ALU_SLT   4'd3
`define ALU_SLTU  4'd4
`define ALU_XOR   4'd5
`define ALU_SRL   4'd6
`define ALU_SRA   4'd7
`define ALU_OR    4'd8
`define ALU_AND   4'd9
`define ALU_PASSB 4'd10

// ALU operand A select
`define A_RS1  2'd0
`define A_PC   2'd1
`define A_ZERO 2'd2

// Write-back select
`define WB_ALU  2'd0
`define WB_MEM  2'd1
`define WB_PC4  2'd2

// Control-flow class (used by the decoder and branch predictors)
`define CF_NONE   3'd0
`define CF_BRANCH 3'd1
`define CF_JAL    3'd2
`define CF_JALR   3'd3
`define CF_CALL   3'd4   // jal/jalr that links to x1 or x5
`define CF_RET    3'd5   // jalr x0, 0(x1|x5)

`endif
